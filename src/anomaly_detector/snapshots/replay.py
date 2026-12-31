"""Replay a synthetic year of daily snapshots from meta.schema_history and score drift detection.

The generated warehouse stores each table as it looks after the last day. ReplaySource rebuilds
"the table as of day D": it takes the schema valid on D from meta.schema_history and reads each
historical column from the final column in the same stable slot (renamed columns keep their slot;
retyped columns are cast back with TRY_CAST). Removed columns are read from archive.<table>, the
generator's pre-removal backup, joined on id. Days with the same schema are profiled in one
GROUP BY query.

The replay models a DuckDB warehouse, whose ordinals are not stable, and its slots are generator
identity, so drift is diffed without ordinal evidence: renames must be inferred from stats.
A simulated reviewer approves the first day's schema and every schema change right after it is
recorded, standing in for the human approval step. That only ever happens in a store marked as a
replay store (SnapshotStore.mark_replay), which live runs and `approve` refuse to use.
"""

from collections import defaultdict
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import duckdb
import pandas as pd

from ..generator.warehouse import WAREHOUSE_FILE
from .collector import collect
from .drift import DriftEvent, diff_schema
from .sources import Column, DuckDBSource, quote
from .store import SnapshotStore, schema_from_rows, schema_id

REVIEWER = "simulated-reviewer"
KINDS = {
    "column_added": "added",
    "column_removed": "removed",
    "column_retyped": "retyped",
    "column_renamed": "renamed",
}


class ReplaySource(DuckDBSource):
    def __init__(self, con, history: dict[str, list[tuple]], as_of: date):
        super().__init__(con, name="replay")
        self.history = history
        self.as_of = as_of
        self.archived = {
            (t, c)
            for t, c in con.execute(
                "SELECT table_name, column_name FROM information_schema.columns "
                "WHERE table_schema = 'archive' AND column_name <> 'id'"
            ).fetchall()
        }

    def table_sql(self, table: str) -> str:
        if not any(t == table for t, _ in self.archived):
            return super().table_sql(table)
        archive = f"{quote('archive')}.{quote(table)}"
        return f"{super().table_sql(table)} LEFT JOIN {archive} USING ({quote('id')})"

    def tables(self) -> list[str]:
        return sorted(self.history)

    def schema(self, table: str) -> list[Column]:
        valid = [
            Column(name, typ, True, slot)
            for name, typ, slot, frm, to in self.history[table]
            if frm <= self.as_of and (to is None or self.as_of <= to)
        ]
        return sorted(valid, key=lambda c: c.ordinal)

    def column_sql(self, table: str, column: Column) -> str:
        final = {slot: (n, t) for n, t, slot, _, to in self.history[table] if to is None}
        if column.ordinal not in final:
            if (table, column.name) in self.archived:
                return quote(column.name)
            return f"CAST(NULL AS {column.data_type})"
        name, typ = final[column.ordinal]
        if typ == column.data_type:
            return quote(name)
        return f"TRY_CAST({quote(name)} AS {column.data_type})"


def load_history(con) -> dict[str, list[tuple]]:
    history = defaultdict(list)
    for table, *row in con.execute(
        "SELECT table_name, column_name, data_type, ordinal_position, valid_from, valid_to "
        "FROM meta.schema_history"
    ).fetchall():
        history[table].append(tuple(row))
    return dict(history)


def segments(rows: list[tuple], start: date, end: date) -> list[tuple[date, date]]:
    """Maximal date ranges within [start, end] over which the schema does not change."""
    cuts = {start}
    for *_, frm, to in rows:
        if start < frm <= end:
            cuts.add(frm)
        if to is not None and start <= to < end:
            cuts.add(to + timedelta(days=1))
    cuts = sorted(cuts)
    return [(s, e - timedelta(days=1)) for s, e in zip(cuts, cuts[1:], strict=False)] + [
        (cuts[-1], end)
    ]


def replay(
    warehouse_dir: Path, store: SnapshotStore, start: date, end: date
) -> list[tuple[date, DriftEvent]]:
    store.mark_replay()
    found = []
    with duckdb.connect(str(Path(warehouse_dir) / WAREHOUSE_FILE), read_only=True) as con:
        history = load_history(con)
        for table in sorted(history):
            frames = [
                collect(
                    ReplaySource(con, history, s), table, s, e,
                    run_id="replay", snapshot_at=datetime.now(UTC),
                )
                for s, e in segments(history[table], start, end)
            ]  # fmt: skip
            df = pd.concat(frames, ignore_index=True)
            days = pd.to_datetime(df["partition_date"].astype(str))
            df["run_id"] = "replay-" + df["partition_date"].astype(str)
            df["snapshot_at"] = (days + pd.Timedelta(days=1)).dt.tz_localize(UTC)
            df["snapshot_at"] = df["snapshot_at"].astype("datetime64[us, UTC]")
            store.append(df)
            found += review_day_by_day(store, table, df)
    return found


def review_day_by_day(
    store: SnapshotStore, table: str, df: pd.DataFrame
) -> list[tuple[date, DriftEvent]]:
    found, approved, last_stats = [], None, {}
    for day, rows in df.groupby("partition_date", sort=True):
        current = schema_from_rows(rows)
        stats = {r["column_name"]: r for r in rows.to_dict("records")}
        at = datetime.combine(day + timedelta(days=1), time(), UTC)
        if approved is None:
            store.approve(table, current, f"{REVIEWER} (baseline)", at)
            approved = current
        elif events := diff_schema(table, approved, current, last_stats, stats):
            sid = schema_id(current)
            for p in store.record_proposals(table, events, day, f"replay-{day}", sid):
                store.resolve(p["proposal_id"], "approved", REVIEWER, at, sid)
            found += [(day, e) for e in events]
            store.approve(table, current, REVIEWER, at)
            approved = current
        last_stats.update(stats)
    return found


def _label_key(a: dict) -> tuple:
    kind = KINDS[a["type"]]
    names = {
        "added": (a["new_name"],),
        "removed": (a["old_name"],),
        "retyped": (a["column"], a["old_type"], a["new_type"]),
        "renamed": (a["old_name"], a["new_name"]),
    }[kind]
    return a["table"], kind, names, date.fromisoformat(a["start_date"])


def _event_key(day: date, e: DriftEvent) -> tuple:
    names = {
        "added": (e.new_name,),
        "removed": (e.old_name,),
        "retyped": (e.column, e.old_type, e.new_type),
        "renamed": (e.old_name, e.new_name),
    }[e.kind]
    return e.table, e.kind, names, day


def evaluate(found: list[tuple[date, DriftEvent]], labels: list[dict]) -> dict:
    """Exact match on table, kind, column names (and types for retypes) and detection day."""
    truth = {_label_key(a) for a in labels if a["type"] in KINDS}
    detected = {_event_key(day, e) for day, e in found}
    per_kind = {}
    for kind in KINDS.values():
        t = {k for k in truth if k[1] == kind}
        d = {k for k in detected if k[1] == kind}
        tp = len(t & d)
        per_kind[kind] = {
            "labels": len(t),
            "detected": len(d),
            "true_positives": tp,
            "precision": tp / len(d) if d else None,
            "recall": tp / len(t) if t else None,
        }
    tp = len(truth & detected)

    def fmt(keys):
        return [
            {"table": k[0], "kind": k[1], "columns": list(k[2]), "day": k[3].isoformat()}
            for k in sorted(keys)
        ]

    return {
        "per_kind": per_kind,
        "overall": {
            "labels": len(truth),
            "detected": len(detected),
            "true_positives": tp,
            "precision": tp / len(detected) if detected else None,
            "recall": tp / len(truth) if truth else None,
        },
        "missed": fmt(truth - detected),
        "false_positives": fmt(detected - truth),
    }
