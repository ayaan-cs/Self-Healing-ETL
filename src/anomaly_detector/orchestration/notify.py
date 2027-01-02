"""Slack incoming-webhook alerts with signed review links. Dry-run unless asked to send.

Each message lists up to `PER_MESSAGE` new proposals with an Approve and a Reject link for one
named reviewer. A link opens the API's review page, where the reviewer enters a reason and
confirms; the signed token is in the URL fragment, so it isn't sent to the server or Slack's
link unfurler. Opening a link records nothing.

Dry run (the default) appends each payload to a local JSONL outbox and makes no HTTP request.
Sending needs `send=True` and the webhook URL in SLACK_WEBHOOK_URL (it contains a secret).
Slack allows incoming webhooks about 1 message per second per channel and answers bursts with
HTTP 429 and a Retry-After header, so sends are spaced at least 1 s apart and a 429 waits for
Retry-After before retrying.
"""

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import httpx

from ..approvals import tokens

WEBHOOK_ENV = "SLACK_WEBHOOK_URL"
PER_MESSAGE = 10
MAX_RETRIES = 3


@dataclass
class RateLimiter:
    min_interval: float = 1.0
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _last: float | None = field(default=None, init=False)

    def wait(self) -> None:
        if self._last is not None:
            gap = self._last + self.min_interval - self.clock()
            if gap > 0:
                self.sleep(gap)
        self._last = self.clock()


def review_links(
    base_url: str, proposal_id: str, secret: bytes, reviewer: str, now: datetime, ttl: timedelta
) -> dict[str, str]:
    base = base_url.rstrip("/")
    return {
        action: f"{base}/review/{proposal_id}#"
        + tokens.issue(secret, proposal_id, action, reviewer, now, ttl)
        for action in ("approve", "reject")
    }


def digest_messages(proposals: list[dict], links: dict[str, dict[str, str]]) -> list[dict]:
    """Block Kit payloads, `PER_MESSAGE` proposals each; `links` maps proposal id to its links."""
    messages = []
    for start in range(0, len(proposals), PER_MESSAGE):
        chunk = proposals[start : start + PER_MESSAGE]
        title = f"{len(proposals)} new proposal(s) awaiting review"
        if len(proposals) > PER_MESSAGE:
            title += f" ({start + 1}-{start + len(chunk)})"
        blocks = [{"type": "header", "text": {"type": "plain_text", "text": title[:150]}}]
        for p in chunk:
            text = f"*{p['source']}* `{p['proposal_id']}`: {p['summary']}"
            link = links.get(p["proposal_id"])
            if link:
                text += f"\n<{link['approve']}|Approve> · <{link['reject']}|Reject>"
            else:
                text += "\nReview it in the approval queue."
            text += f"\nExpires {p['expires_at'][:16]} UTC. Approving records a decision only."
            blocks.append({"type": "section", "text": {"type": "mrkdwn", "text": text[:3000]}})
        messages.append({"text": title, "blocks": blocks})
    return messages


class SlackNotifier:
    def __init__(
        self,
        outbox: Path,
        send: bool = False,
        webhook_url: str | None = None,
        limiter: RateLimiter | None = None,
        client: httpx.Client | None = None,
    ):
        self.outbox = Path(outbox)
        self.send_enabled = send
        self.limiter = limiter or RateLimiter()
        self.client = client
        self.webhook_url = None
        if send:
            self.webhook_url = webhook_url or os.environ.get(WEBHOOK_ENV)
            if not self.webhook_url or not self.webhook_url.startswith("https://"):
                raise RuntimeError(f"sending to Slack needs an https webhook URL in {WEBHOOK_ENV}")

    def send(self, payload: dict) -> str:
        if not self.send_enabled:
            self.outbox.parent.mkdir(parents=True, exist_ok=True)
            with open(self.outbox, "a") as f:
                f.write(json.dumps({"dry_run": True, "payload": payload}) + "\n")
            return "dry-run"
        client = self.client or httpx.Client(timeout=10)
        try:
            for _ in range(MAX_RETRIES + 1):
                self.limiter.wait()
                r = client.post(self.webhook_url, json=payload)
                if r.status_code != 429:
                    r.raise_for_status()
                    return "sent"
                self.limiter.sleep(float(r.headers.get("Retry-After", "1")))
            raise RuntimeError(f"Slack kept answering 429 after {MAX_RETRIES} retries")
        finally:
            if self.client is None:
                client.close()
