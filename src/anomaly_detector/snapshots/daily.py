"""One daily run against a live source: collect, diff against the approved schema, record.

Drift is only recorded as proposals; approving a schema is the human `approve` step.
"""

from datetime import UTC, date, datetime

from .collector import collect
from .drift import DriftEvent, diff_schema
from .sources import Source
from .store import SnapshotStore, schema_from_rows


def run_daily(
    source: Source, store: SnapshotStore, day: date, run_id: str, now: datetime | None = None
) -> dict[str, list[DriftEvent] | None]:
    """Returns drift per table; None means the table has no approved schema yet."""
    now = now or datetime.now(UTC)
    results: dict[str, list[DriftEvent] | None] = {}
    for table in source.tables():
        history = store.read(table)
        snap = collect(source, table, day, day, run_id=run_id, snapshot_at=now)
        store.append(snap)
        approved = store.approved_schema(table)
        if approved is None:
            results[table] = None
            continue
        latest_seen = history.sort_values(["snapshot_at", "partition_date"])
        latest_seen = latest_seen.drop_duplicates("column_name", keep="last")
        events = diff_schema(
            table,
            approved,
            schema_from_rows(snap),
            {r["column_name"]: r for r in latest_seen.to_dict("records")},
            {r["column_name"]: r for r in snap.to_dict("records")},
        )
        store.record_proposals(events, day, run_id)
        results[table] = events
    return results


def approve_latest(store: SnapshotStore, table: str, approved_by: str) -> None:
    """Human step: accept the schema in the table's most recent snapshot as the new baseline."""
    rows = store.read(table)
    if rows.empty:
        raise ValueError(f"no snapshots for table {table!r}")
    latest = rows[rows["snapshot_at"] == rows["snapshot_at"].max()]
    latest = latest[latest["partition_date"] == latest["partition_date"].max()]
    store.approve(table, schema_from_rows(latest), approved_by, datetime.now(UTC))
