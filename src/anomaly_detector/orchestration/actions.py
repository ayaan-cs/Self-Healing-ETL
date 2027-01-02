"""What an approved proposal does, run only by the apply flow, one decision at a time.

Every handler receives a decision that a person approved with a signed token (the queue's
`approved_actions`) and does exactly the one thing that proposal asked for:

- accept_schema_change: approve the proposal's schema as the table's baseline (Phase 2).
- confirm_anomaly: append the alert as a confirmed anomaly to <store>/anomaly/confirmed.jsonl.
- promote_model: point the registry alias named in the proposal at the proposed version.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from ..approvals.queue import ApprovalQueue
from ..snapshots.daily import approve_schema
from ..snapshots.store import SnapshotStore
from .registry import Registry


@dataclass(frozen=True)
class ActionContext:
    queue: ApprovalQueue
    store: Path | None
    registry: Registry | None
    now: datetime


def _who(decision: dict) -> str:
    return f"{decision['actor']} (decision {decision['decision_seq']})"


def accept_schema_change(decision: dict, ctx: ActionContext) -> str:
    if ctx.store is None:
        raise ValueError("accepting a schema change needs the snapshot store")
    d = decision["details"]
    resolved = approve_schema(
        SnapshotStore(ctx.store), d["table"], d["schema_id"], _who(decision), ctx.now
    )
    return f"approved schema {d['schema_id']} of {d['table']}: " + ", ".join(
        f"{len(v)} proposals {k}" for k, v in resolved.items()
    )


def confirm_anomaly(decision: dict, ctx: ActionContext) -> str:
    if ctx.store is None:
        raise ValueError("confirming an anomaly needs the snapshot store")
    SnapshotStore(ctx.store).ensure_live()
    path = Path(ctx.store) / "anomaly" / "confirmed.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "decision_seq": decision["decision_seq"],
        "proposal_id": decision["proposal_id"],
        "confirmed_by": decision["actor"],
        "confirmed_at": decision["decided_at"],
        "reason": decision["reason"],
        "alert": decision["details"],
    }
    with open(path, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")
    return f"recorded confirmed anomaly in {path.name}"


def promote_model(decision: dict, ctx: ActionContext) -> str:
    if ctx.registry is None:
        raise ValueError("promoting a model needs the registry")
    r = ctx.registry.set_alias(ctx.queue, decision["decision_seq"], ctx.now)
    return f"{r['name']}@{r['alias']} -> version {r['version']} (by {r['set_by']})"


HANDLERS = {
    "accept_schema_change": accept_schema_change,
    "confirm_anomaly": confirm_anomaly,
    "promote_model": promote_model,
}
