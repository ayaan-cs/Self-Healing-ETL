"""Collect one snapshot of a table: per-day, per-column stats plus the table's schema."""

from datetime import date, datetime, timedelta

import pandas as pd
import pyarrow

from .format import ARROW_SCHEMA, validate
from .sources import QUANTILES, Column, Source

DATE_COLUMN = "event_date"


def collect(
    source: Source,
    table: str,
    start: date,
    end: date,
    *,
    run_id: str,
    snapshot_at: datetime,
    date_column: str | None = DATE_COLUMN,
    columns: list[Column] | None = None,
) -> pd.DataFrame:
    """Profile `table` for every day in [start, end]; days without rows get row_count 0.

    `date_column` matches case-insensitively (Snowflake reports unquoted names in upper case).
    If the table has no such column, the whole table is one partition dated `end`.
    """
    columns = columns if columns is not None else source.schema(table)
    wanted = (date_column or "").lower()
    date_column = next((c.name for c in columns if c.name.lower() == wanted), None)
    if date_column is None:
        start = end
    stats = {(r["partition_date"], r["column_name"]): r for r in source.profile(
        table, columns, date_column, start, end
    )}  # fmt: skip
    empty = {"row_count": 0, "null_count": 0, "distinct_count": 0, **dict.fromkeys(QUANTILES)}
    rows = []
    for i in range((end - start).days + 1):
        day = start + timedelta(days=i)
        for col in columns:
            s = stats.get((day, col.name), empty)
            rows.append(
                {
                    "run_id": run_id,
                    "snapshot_at": snapshot_at,
                    "source": source.name,
                    "table_name": table,
                    "partition_date": day,
                    "column_name": col.name,
                    "ordinal": col.ordinal,
                    "data_type": col.data_type,
                    "nullable": col.nullable,
                    "row_count": s["row_count"],
                    "null_count": s["null_count"],
                    "null_pct": s["null_count"] / s["row_count"] if s["row_count"] else None,
                    "distinct_count": s["distinct_count"],
                    **{q: s[q] for q in QUANTILES},
                }
            )
    return validate(pyarrow.Table.from_pylist(rows, ARROW_SCHEMA).to_pandas())
