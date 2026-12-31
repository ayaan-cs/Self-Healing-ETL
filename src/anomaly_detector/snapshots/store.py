"""Append-only storage for snapshots, approved schemas and drift proposals.

Layout of `root`:
  snapshots/table=<table>/date=<YYYY-MM-DD>/part-<run_id>.parquet   snapshot rows
  approvals.jsonl   approved schemas, one JSON line per approval; the latest per table is current
  proposals.jsonl   detected drift and its resolutions; nothing here is ever applied automatically
  REPLAY            marker: the store holds a simulated replay (with simulated approvals)

Nothing is overwritten. An append writes every file under a temporary name first, then links
each into place with os.link, which fails if the target exists. If any link fails, the files
this append already linked are removed again, so an append lands completely or not at all.
"""

import hashlib
import json
import os
import re
import uuid
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pyarrow
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .format import ARROW_SCHEMA, validate
from .sources import Column

RUN_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


def schema_id(columns: list[Column]) -> str:
    """Identifies a schema by its column names, types and nullability (not ordinals)."""
    key = sorted((c.name, c.data_type, c.nullable) for c in columns)
    return hashlib.sha1(json.dumps(key).encode()).hexdigest()[:12]


def event_key(table: str, event) -> str:
    fields = [table, event.kind, event.column, event.old_name, event.new_name]
    return json.dumps([*fields, event.old_type, event.new_type])


class SnapshotStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.snapshots = self.root / "snapshots"
        self.approvals = self.root / "approvals.jsonl"
        self.proposals = self.root / "proposals.jsonl"
        self.replay_marker = self.root / "REPLAY"

    def is_replay(self) -> bool:
        return self.replay_marker.exists()

    def mark_replay(self) -> None:
        """Claim the store for a replay; refuses a store that already holds anything else."""
        if self.root.exists() and any(self.root.iterdir()) and not self.is_replay():
            raise ValueError(f"{self.root} is not empty and not a replay store; use a new path")
        self.root.mkdir(parents=True, exist_ok=True)
        self.replay_marker.touch()

    def ensure_live(self) -> None:
        if self.is_replay():
            raise ValueError(f"{self.root} is a replay store with simulated approvals")

    def append(self, df: pd.DataFrame) -> list[Path]:
        df = validate(df)
        planned = []
        for (table, day, run_id), group in df.groupby(
            ["table_name", "partition_date", "run_id"], sort=False
        ):
            if not RUN_ID.match(run_id):
                raise ValueError(f"run_id {run_id!r} must match {RUN_ID.pattern}")
            path = self.snapshots / f"table={table}" / f"date={day}" / f"part-{run_id}.parquet"
            if path.exists():
                raise FileExistsError(path)
            planned.append((path, group))

        tmp_suffix = f".{uuid.uuid4().hex}.tmp"
        staged, linked = [], []
        try:
            for path, group in planned:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + tmp_suffix)
                arrow = pyarrow.Table.from_pandas(group, ARROW_SCHEMA, preserve_index=False)
                pq.write_table(arrow, tmp)
                staged.append((tmp, path))
            for tmp, path in staged:
                os.link(tmp, path)
                linked.append(path)
        except BaseException:
            for path in linked:
                path.unlink()
            raise
        finally:
            for tmp, _ in staged:
                tmp.unlink(missing_ok=True)
        return linked

    def read(self, table: str) -> pd.DataFrame:
        files = sorted(str(p) for p in (self.snapshots / f"table={table}").glob("*/*.parquet"))
        if not files:
            return ARROW_SCHEMA.empty_table().to_pandas()
        return ds.dataset(files, schema=ARROW_SCHEMA, format="parquet").to_table().to_pandas()

    def tables(self) -> list[str]:
        return sorted(p.name.removeprefix("table=") for p in self.snapshots.glob("table=*"))

    def find_schema(self, table: str, sid: str) -> list[Column] | None:
        """The columns of any snapshot of `table` whose schema has id `sid`."""
        rows = self.read(table)
        for _, group in rows.groupby(["run_id", "partition_date"], sort=False):
            columns = schema_from_rows(group)
            if schema_id(columns) == sid:
                return columns
        return None

    def approve(
        self, table: str, columns: list[Column], approved_by: str, approved_at: datetime
    ) -> None:
        record = {
            "table": table,
            "schema_id": schema_id(columns),
            "approved_by": approved_by,
            "approved_at": approved_at.isoformat(),
            "columns": [asdict(c) for c in columns],
        }
        self._append_line(self.approvals, record)

    def approved_schema(self, table: str) -> list[Column] | None:
        latest = None
        for record in self._lines(self.approvals):
            if record["table"] == table:
                latest = record
        return None if latest is None else [Column(**c) for c in latest["columns"]]

    def open_proposals(self, table: str | None = None) -> list[dict]:
        """Proposals whose latest status is still "proposed"."""
        latest: dict[str, dict] = {}
        for record in self._lines(self.proposals):
            if "event_key" in record:
                latest[record["proposal_id"]] = record
            else:
                latest[record["proposal_id"]] = {**latest[record["proposal_id"]], **record}
        return [
            p
            for p in latest.values()
            if p["status"] == "proposed" and (table is None or p["table"] == table)
        ]

    def record_proposals(
        self, table: str, events: list, detected_on: date, run_id: str, sid: str
    ) -> list[dict]:
        """Record events not already open for `table`; returns the newly recorded proposals."""
        open_keys = {p["event_key"] for p in self.open_proposals(table)}
        new = []
        for e in events:
            key = event_key(table, e)
            if key in open_keys:
                continue
            record = {
                "proposal_id": hashlib.sha1(f"{key}{detected_on}".encode()).hexdigest()[:12],
                "event_key": key,
                "detected_on": detected_on.isoformat(),
                "run_id": run_id,
                "schema_id": sid,
                **asdict(e),
                "status": "proposed",
            }
            self._append_line(self.proposals, record)
            new.append(record)
        return new

    def resolve(self, proposal_id: str, status: str, by: str, at: datetime, sid: str) -> None:
        record = {
            "proposal_id": proposal_id,
            "status": status,
            "resolved_by": by,
            "resolved_at": at.isoformat(),
            "approved_schema_id": sid,
        }
        self._append_line(self.proposals, record)

    def proposals_list(self) -> list[dict]:
        return [r for r in self._lines(self.proposals) if "event_key" in r]

    def _append_line(self, path: Path, record: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def _lines(self, path: Path):
        if path.exists():
            with open(path) as f:
                yield from (json.loads(line) for line in f if line.strip())


def schema_from_rows(rows: pd.DataFrame) -> list[Column]:
    """The schema recorded in one table-day's snapshot rows."""
    rows = rows.sort_values("ordinal")
    return [
        Column(r.column_name, r.data_type, bool(r.nullable), int(r.ordinal))
        for r in rows.itertuples()
    ]
