"""HTTP API over the approval queue: read endpoints and decision endpoints. Records only.

Approving or rejecting needs a signed, single-use token for that proposal and action; the
decision is recorded with the token's person, the time and the given reason. No endpoint runs,
schedules or triggers anything: approved actions are carried out by separate flows (Phase 5).
This module deliberately imports nothing from the snapshot store or the detectors.
"""

import logging
import re
from collections.abc import Callable
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from .queue import STATES, ApprovalQueue, NotPending, TokenAlreadyUsed, UnknownProposal, utcnow
from .tokens import ACTIONS, InvalidToken, verify

log = logging.getLogger(__name__)
NOT_EXECUTED = "Decision recorded only. Nothing was run; approved actions run as separate flows."
PROPOSAL_ID = re.compile(r"^[0-9a-f]{16}$")

# The signed token travels in the URL fragment, which browsers never send to the server, so it
# stays out of access logs and link previews. Opening the page records nothing: a decision needs
# the reviewer to enter a reason and press the button, which POSTs to the decision endpoint.
REVIEW_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Review proposal</title>
<meta name="referrer" content="no-referrer">
<style>body{font:16px system-ui;max-width:42rem;margin:2rem auto;padding:0 1rem}
pre{background:#f4f4f4;padding:1rem;overflow:auto}textarea{width:100%;height:5rem}</style>
</head><body>
<h1 id="title">Review proposal</h1>
<p id="summary"></p><p id="meta"></p><pre id="details"></pre>
<label for="reason">Reason (recorded with your decision)</label>
<textarea id="reason"></textarea>
<p><button id="go" disabled></button></p><p id="result"></p>
<script>
const pid = location.pathname.split("/").pop();
const token = decodeURIComponent(location.hash.slice(1));
const $ = (id) => document.getElementById(id);
let claims = null;
try {
  const b64 = token.split(".")[1].replace(/-/g, "+").replace(/_/g, "/");
  claims = JSON.parse(atob(b64));
} catch (e) {}
fetch("../proposals/" + pid).then((r) => r.json()).then((p) => {
  $("summary").textContent = p.summary;
  $("meta").textContent = "State: " + p.state + ". Expires " + p.expires_at + ".";
  $("details").textContent = JSON.stringify(p.details, null, 2);
});
if (!claims || claims.pid !== pid) {
  $("result").textContent = "This link has no valid token for this proposal.";
} else {
  $("title").textContent = (claims.act === "approve" ? "Approve" : "Reject") + " as " + claims.sub;
  $("go").textContent = claims.act === "approve" ? "Approve" : "Reject";
  $("go").disabled = false;
  $("go").onclick = async () => {
    $("go").disabled = true;
    const r = await fetch("../proposals/" + pid + "/" + claims.act, {
      method: "POST", headers: {"content-type": "application/json"},
      body: JSON.stringify({token: token, reason: $("reason").value}),
    });
    const body = await r.json();
    $("result").textContent = r.ok ? "Recorded: " + body.decision.state + ". " + body.note
                                   : "Not recorded: " + JSON.stringify(body.detail);
  };
}
</script></body></html>
"""


class DecisionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    token: str = Field(min_length=1, max_length=4096)
    reason: str = Field(min_length=1, max_length=2000)


def create_app(
    queue: ApprovalQueue, secret: bytes, clock: Callable[[], datetime] = utcnow
) -> FastAPI:
    app = FastAPI(
        title="Approval queue",
        description="Review proposals and record decisions. Nothing runs from this API.",
    )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/proposals")
    def list_proposals(
        state: Literal[STATES] | None = None, limit: int = Query(100, ge=1, le=1000)
    ) -> list[dict]:
        return queue.list_proposals(state, limit, now=clock())

    @app.get("/proposals/{proposal_id}")
    def get_proposal(proposal_id: str) -> dict:
        proposal = queue.get(proposal_id, now=clock())
        if proposal is None:
            raise HTTPException(404, "unknown proposal")
        return proposal

    @app.get("/review/{proposal_id}", response_class=HTMLResponse)
    def review_page(proposal_id: str) -> str:
        if not PROPOSAL_ID.match(proposal_id) or queue.get(proposal_id, now=clock()) is None:
            raise HTTPException(404, "unknown proposal")
        return REVIEW_PAGE

    @app.get("/decisions")
    def list_decisions(limit: int = Query(100, ge=1, le=1000)) -> list[dict]:
        return queue.decisions(limit, now=clock())

    def decide(proposal_id: str, action: str, body: DecisionRequest) -> dict:
        now = clock()
        try:
            claims = verify(secret, body.token, now)
        except InvalidToken as e:
            log.warning("rejected %s of %s: %s", action, proposal_id, e)
            raise HTTPException(401, f"invalid token: {e}") from None
        if claims.pid != proposal_id or claims.act != action:
            log.warning("rejected %s of %s: token is for %s", action, proposal_id, claims.act)
            raise HTTPException(401, "token is not for this proposal and action")
        try:
            decision = queue.decide(
                proposal_id, ACTIONS[action], claims.sub, body.reason, claims.tid, now
            )
        except UnknownProposal:
            raise HTTPException(404, "unknown proposal") from None
        except TokenAlreadyUsed:
            raise HTTPException(409, "token already used") from None
        except NotPending as e:
            raise HTTPException(409, str(e)) from None
        log.info("%s %s by %s", decision["state"], proposal_id, claims.sub)
        return {"decision": decision, "executed": False, "note": NOT_EXECUTED}

    @app.post("/proposals/{proposal_id}/approve")
    def approve(proposal_id: str, body: DecisionRequest) -> dict:
        return decide(proposal_id, "approve", body)

    @app.post("/proposals/{proposal_id}/reject")
    def reject(proposal_id: str, body: DecisionRequest) -> dict:
        return decide(proposal_id, "reject", body)

    return app
