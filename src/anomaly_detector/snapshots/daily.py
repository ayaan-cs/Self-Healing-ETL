"""One daily run against a live source: collect, diff against the approved schema, record.

Drift is only recorded as proposals, each change once while it stays open. Approving is the
separate human step `approve_schema`, which names the exact schema the reviewer looked at.
"""

from datetime import UTC, date, datetime

from .collector import collect
from .drift import DriftEvent, diff_schema
from .sources import Column, Source
from .store import SnapshotStore, schema_from_rows, schema_id


def run_daily(
    source: Source, store: SnapshotStore, day: date, run_id: str, now: datetime | None = None
) -> dict[str, tuple[str, list[DriftEvent] | None]]:
    """Returns (schema_id, drift) per table; drift None means no approved schema yet."""
    store.ensure_live()
    now = now or datetime.now(UTC)
    results = {}
    for table in source.tables():
        history = store.read(table)
        snap = collect(source, table, day, day, run_id=run_id, snapshot_at=now)
        store.append(snap)
        current = schema_from_rows(snap)
        sid = schema_id(current)
        approved = store.approved_schema(table)
        if approved is None:
            results[table] = (sid, None)
            continue
        latest_seen = history.sort_values(["snapshot_at", "partition_date"])
        latest_seen = latest_seen.drop_duplicates("column_name", keep="last")
        events = diff_schema(
            table,
            approved,
            current,
            {r["column_name"]: r for r in latest_seen.to_dict("records")},
            {r["column_name"]: r for r in snap.to_dict("records")},
            use_ordinals=source.stable_ordinals,
        )
        store.record_proposals(table, events, day, run_id, sid)
        results[table] = (sid, events)
    return results


def approve_schema(
    store: SnapshotStore, table: str, sid: str, approved_by: str, now: datetime | None = None
) -> dict[str, list[str]]:
    """Human step: approve the schema with id `sid` (as shown with the proposals) for `table`.

    Open proposals whose change is part of the approved schema become "approved"; the rest
    become "superseded". Returns proposal ids by new status.
    """
    store.ensure_live()
    now = now or datetime.now(UTC)
    columns = store.find_schema(table, sid)
    if columns is None:
        raise ValueError(f"no snapshot of {table!r} has schema id {sid!r}")
    store.approve(table, columns, approved_by, now)
    resolved = {"approved": [], "superseded": []}
    for p in store.open_proposals(table):
        status = "approved" if reflects(columns, p) else "superseded"
        store.resolve(p["proposal_id"], status, approved_by, now, sid)
        resolved[status].append(p["proposal_id"])
    return resolved


def reflects(columns: list[Column], p: dict) -> bool:
    """Whether a schema contains the change a proposal describes."""
    types = {c.name: c.data_type for c in columns}
    if p["kind"] == "added":
        return types.get(p["new_name"]) == p["new_type"]
    if p["kind"] == "removed":
        return p["old_name"] not in types
    if p["kind"] == "retyped":
        return types.get(p["column"]) == p["new_type"]
    return p["old_name"] not in types and types.get(p["new_name"]) == p["new_type"]
