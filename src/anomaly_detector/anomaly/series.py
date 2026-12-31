"""Turn a table's snapshots into daily metric series.

One series per (metric, column):
  rows      log1p(row_count) for the table (column "")
  null_pct  share of NULLs per column
  p50, iqr  median and p75 - p25 per numeric column
Fixed technical columns (id, event_date, created_at) are skipped. Days with no rows carry no
column metrics.
"""

import numpy as np
import pandas as pd

FAMILY = {"rows": "rows", "null_pct": "nulls", "p50": "quantiles", "iqr": "quantiles"}
SKIP_COLUMNS = {"id", "event_date", "created_at"}


def table_series(snap: pd.DataFrame) -> dict[tuple[str, str], pd.Series]:
    """`snap`: one table's snapshot rows, at most one run per partition_date."""
    snap = snap.sort_values(["partition_date", "snapshot_at"])
    snap = snap.drop_duplicates(["partition_date", "column_name"], keep="last")
    days = pd.to_datetime(snap["partition_date"].astype(str))
    snap = snap.assign(day=days.values)
    rows = snap.drop_duplicates("day").set_index("day")["row_count"]
    out = {("rows", ""): np.log1p(rows.astype(float))}
    present = snap[(snap["row_count"] > 0) & ~snap["column_name"].isin(SKIP_COLUMNS)]
    for column, g in present.groupby("column_name", sort=True):
        g = g.set_index("day")
        out[("null_pct", column)] = g["null_pct"].astype(float)
        numeric = g[g["p50"].notna()]
        if len(numeric):
            out[("p50", column)] = numeric["p50"].astype(float)
            out[("iqr", column)] = (numeric["p75"] - numeric["p25"]).astype(float)
    return out
