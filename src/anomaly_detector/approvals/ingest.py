"""Record Phase 2 drift proposals and Phase 3 anomaly alerts in the approval queue.

Reads the snapshot store only; nothing in the store changes. Re-running is a no-op for anything
already recorded. A newer proposal on the same subject (the same table column for drift, the
same detector series for anomalies) supersedes an older one that is still pending.
"""

from datetime import datetime
from pathlib import Path

import pandas as pd

from ..snapshots.store import SnapshotStore
from .queue import ApprovalQueue, NewProposal, utcnow


def drift_proposals(store: SnapshotStore) -> list[NewProposal]:
    """Open drift proposals; approving one would authorize accepting the schema change."""
    out = []
    for p in sorted(store.open_proposals(), key=lambda p: (p["detected_on"], p["proposal_id"])):
        out.append(
            NewProposal(
                source="drift",
                source_ref=p["proposal_id"],
                subject=f"drift:{p['table']}:{p['column']}",
                table=p["table"],
                action="accept_schema_change",
                summary=(
                    f"{p['certainty']} {p['kind']} {p['column']} in {p['table']} "
                    f"(schema {p['schema_id']}, detected {p['detected_on']})"
                ),
                details=p,
            )
        )
    return out


def anomaly_proposals(store: SnapshotStore) -> list[NewProposal]:
    """Recorded alerts; approving one would confirm the anomaly as real (rejecting: false alarm)."""
    files = sorted((store.root / "anomaly").glob("alerts-*.parquet"))
    if not files:
        return []
    alerts = pd.concat(
        [pd.read_parquet(f).assign(alert_file=f.name) for f in files], ignore_index=True
    )
    alerts["day"] = pd.to_datetime(alerts["day"]).dt.date.astype(str)
    alerts = alerts.sort_values(["day", "table", "detector", "metric", "column"], kind="stable")
    out = []
    for a in alerts.to_dict("records"):
        series = f"{a['detector']}:{a['table']}:{a['metric']}:{a['column']}"
        target = f"{a['metric']} {a['column']}".strip() or "multivariate"
        out.append(
            NewProposal(
                source="anomaly",
                source_ref=f"{series}:{a['day']}",
                subject=f"anomaly:{series}",
                table=a["table"],
                action="confirm_anomaly",
                summary=(
                    f"{a['detector']} alert on {a['table']} {target} for {a['day']}: "
                    f"score {a['score']:.2f} vs threshold {a['threshold']:.2f}"
                ),
                details={k: (float(v) if k in ("score", "threshold") else v) for k, v in a.items()},
            )
        )
    return out


def ingest(
    queue: ApprovalQueue,
    store_root: Path,
    now: datetime | None = None,
    allow_replay: bool = False,
) -> dict[str, list[str]]:
    """Record every open proposal of the store; returns the ids of the new ones per source."""
    store = SnapshotStore(store_root)
    if store.is_replay() and not allow_replay:
        raise ValueError(f"{store_root} is a replay store; pass allow_replay for a demo queue")
    now = now or utcnow()
    new = {"drift": [], "anomaly": []}
    for p in drift_proposals(store) + anomaly_proposals(store):
        pid = queue.add(p, now)
        if pid is not None:
            new[p.source].append(pid)
    return new
