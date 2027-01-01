"""The snapshot row format: one row per (run, table, partition day, column).

Table-level facts (row_count) and the column's schema (data_type, nullable, ordinal) are repeated
on every column row, so any single Parquet file fully describes its table on that day.
"""

import pandas as pd
import pandera.pandas as pa
import pyarrow

from .sources import QUANTILES, is_numeric

ARROW_SCHEMA = pyarrow.schema(
    [
        ("run_id", pyarrow.string()),
        ("snapshot_at", pyarrow.timestamp("us", tz="UTC")),
        ("source", pyarrow.string()),
        ("table_name", pyarrow.string()),
        ("partition_date", pyarrow.date32()),
        ("column_name", pyarrow.string()),
        ("ordinal", pyarrow.int64()),
        ("data_type", pyarrow.string()),
        ("nullable", pyarrow.bool_()),
        ("row_count", pyarrow.int64()),
        ("null_count", pyarrow.int64()),
        ("null_pct", pyarrow.float64()),
        ("distinct_count", pyarrow.int64()),
        *[(q, pyarrow.float64()) for q in QUANTILES],
    ]
)


def _quantiles_ordered(df: pd.DataFrame) -> pd.Series:
    ok = pd.Series(True, index=df.index)
    keys = list(QUANTILES)
    for lo, hi in zip(keys, keys[1:], strict=False):
        tolerance = 1e-9 * df[[lo, hi]].abs().max(axis=1)
        ok &= df[lo].isna() | df[hi].isna() | (df[lo] <= df[hi] + tolerance)
    return ok


PARTITION = ["run_id", "table_name", "partition_date"]


def _null_pct_matches(df: pd.DataFrame) -> pd.Series:
    expected = df["null_count"] / df["row_count"].where(df["row_count"] > 0)
    return df["null_pct"].isna() | ((df["null_pct"] - expected).abs() <= 1e-9)


def _row_count_per_partition(df: pd.DataFrame) -> pd.Series:
    return df.groupby(PARTITION)["row_count"].transform("nunique") == 1


def _quantiles_only_numeric(df: pd.DataFrame) -> pd.Series:
    numeric = df["data_type"].map(is_numeric).astype(bool)
    return numeric | df[list(QUANTILES)].isna().all(axis=1)


def _ordinal_unique_per_partition(df: pd.DataFrame) -> pd.Series:
    return ~df.duplicated([*PARTITION, "ordinal"], keep=False)


def _distinct_if_values(df: pd.DataFrame) -> pd.Series:
    return (df["row_count"] == df["null_count"]) | (df["distinct_count"] >= 1)


SNAPSHOT_SCHEMA = pa.DataFrameSchema(
    {
        "run_id": pa.Column(str),
        "snapshot_at": pa.Column(pd.DatetimeTZDtype("us", "UTC")),
        "source": pa.Column(str),
        "table_name": pa.Column(str),
        "partition_date": pa.Column(pa.Date),
        "column_name": pa.Column(str),
        "ordinal": pa.Column(int, pa.Check.ge(1)),
        "data_type": pa.Column(str, pa.Check.str_length(min_value=1)),
        "nullable": pa.Column(bool),
        "row_count": pa.Column(int, pa.Check.ge(0)),
        "null_count": pa.Column(int, pa.Check.ge(0)),
        "null_pct": pa.Column(float, pa.Check.in_range(0, 1), nullable=True),
        "distinct_count": pa.Column(int, pa.Check.ge(0)),
        **{q: pa.Column(float, nullable=True) for q in QUANTILES},
    },
    checks=[
        pa.Check(lambda df: df["null_count"] <= df["row_count"], name="nulls_le_rows"),
        pa.Check(
            lambda df: df["distinct_count"] <= df["row_count"] - df["null_count"],
            name="distinct_le_non_null",
        ),
        pa.Check(
            lambda df: df["null_pct"].isna() == (df["row_count"] == 0), name="null_pct_iff_rows"
        ),
        pa.Check(_quantiles_ordered, name="quantiles_ordered"),
        pa.Check(_null_pct_matches, name="null_pct_matches_counts"),
        pa.Check(_row_count_per_partition, name="one_row_count_per_partition"),
        pa.Check(_quantiles_only_numeric, name="quantiles_only_numeric"),
        pa.Check(_ordinal_unique_per_partition, name="ordinal_unique_per_partition"),
        pa.Check(_distinct_if_values, name="distinct_if_non_null"),
    ],
    unique=["run_id", "table_name", "partition_date", "column_name"],
    strict=True,
    ordered=True,
)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    # pandera 0.37 + pandas 3 crash while reporting `unique` failures on a duplicated index.
    return SNAPSHOT_SCHEMA.validate(df.reset_index(drop=True), lazy=True)
