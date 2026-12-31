"""Append-only storage for snapshots, approved schemas and drift proposals.

Layout of `root`:
  snapshots/table=<table>/date=<YYYY-MM-DD>/part-<run_id>.parquet   snapshot rows
  approvals.jsonl   approved schemas, one JSON line per approval; the latest per table is current
  proposals.jsonl   detected drift awaiting review; nothing here is ever applied automatically

Nothing is overwritten: each Parquet file is opened with mode "xb", so writing the same
(table, date, run_id) twice raises FileExistsError.
"""

import json
import re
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


class SnapshotStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.snapshots = self.root / "snapshots"
        self.approvals = self.root / "approvals.jsonl"
        self.proposals = self.root / "proposals.jsonl"

    def append(self, df: pd.DataFrame) -> list[Path]:
        df = validate(df)
        written = []
        for (table, day, run_id), group in df.groupby(
            ["table_name", "partition_date", "run_id"], sort=False
        ):
            if not RUN_ID.match(run_id):
                raise ValueError(f"run_id {run_id!r} must match {RUN_ID.pattern}")
            path = self.snapshots / f"table={table}" / f"date={day}" / f"part-{run_id}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            arrow = pyarrow.Table.from_pandas(group, ARROW_SCHEMA, preserve_index=False)
            with open(path, "xb") as f:
                pq.write_table(arrow, f)
            written.append(path)
        return written

    def read(self, table: str) -> pd.DataFrame:
        files = sorted(str(p) for p in (self.snapshots / f"table={table}").glob("*/*.parquet"))
        if not files:
            return ARROW_SCHEMA.empty_table().to_pandas()
        return ds.dataset(files, schema=ARROW_SCHEMA, format="parquet").to_table().to_pandas()

    def tables(self) -> list[str]:
        return sorted(p.name.removeprefix("table=") for p in self.snapshots.glob("table=*"))

    def approve(
        self, table: str, columns: list[Column], approved_by: str, approved_at: datetime
    ) -> None:
        record = {
            "table": table,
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

    def record_proposals(self, events: list, detected_on: date, run_id: str) -> None:
        for e in events:
            record = {"detected_on": detected_on.isoformat(), "run_id": run_id, **asdict(e)}
            self._append_line(self.proposals, {**record, "status": "proposed"})

    def proposals_list(self) -> list[dict]:
        return list(self._lines(self.proposals))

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
