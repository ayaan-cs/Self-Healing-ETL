"""Collector, snapshot format and append-only store."""

from datetime import UTC, date, datetime, timedelta
from unittest import mock

import duckdb
import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest
from conftest import CFG

from anomaly_detector.snapshots import store as store_module
from anomaly_detector.snapshots.collector import collect
from anomaly_detector.snapshots.format import validate
from anomaly_detector.snapshots.sources import QUANTILES, DuckDBSource, SnowflakeSource
from anomaly_detector.snapshots.store import SnapshotStore

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def first_table(con) -> str:
    return DuckDBSource(con).tables()[0]


def snapshot(con, day=CFG.start_date, run_id="r1"):
    return collect(DuckDBSource(con), first_table(con), day, day, run_id=run_id, snapshot_at=NOW)


def test_collect_matches_direct_computation(con):
    source = DuckDBSource(con)
    checked = 0
    for table in source.tables():
        for offset in (0, 10, 45, CFG.n_days - 1):
            day = CFG.start_date + timedelta(days=offset)
            snap = collect(source, table, day, day, run_id="r1", snapshot_at=NOW)
            data = con.execute(f"SELECT * FROM {table} WHERE event_date = ?", [day]).df()
            for row in snap.itertuples():
                values = data[row.column_name]
                assert row.row_count == len(data)
                assert row.null_count == values.isna().sum()
                assert row.distinct_count == values.nunique()
                assert row.null_pct == pytest.approx(values.isna().mean())
                numeric = pd.api.types.is_numeric_dtype(values)
                if numeric and not pd.api.types.is_bool_dtype(values) and values.notna().any():
                    expected = np.quantile(values.dropna().astype(float), list(QUANTILES.values()))
                    assert [getattr(row, q) for q in QUANTILES] == pytest.approx(expected)
                else:
                    assert all(pd.isna(getattr(row, q)) for q in QUANTILES)
                checked += 1
    assert checked > 100


def test_days_without_rows_are_recorded_as_empty(con):
    snap = snapshot(con, day=CFG.end_date + timedelta(days=1))
    assert (snap["row_count"] == 0).all()
    assert snap["null_pct"].isna().all()


def test_table_without_date_column_is_one_partition():
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT range AS x FROM range(10)")
    day1, day3 = date(2025, 1, 1), date(2025, 1, 3)
    snap = collect(DuckDBSource(con), "t", day1, day3, run_id="r", snapshot_at=NOW)
    assert snap["partition_date"].tolist() == [day3]
    assert snap["row_count"].tolist() == [10]


def at(df: pd.DataFrame, where, **values) -> pd.DataFrame:
    df = df.copy()
    idx = df.index[where(df)][0]
    for k, v in values.items():
        df.loc[idx, k] = v
    return df


NON_NUMERIC = ("DATE", "TIMESTAMP", "VARCHAR", "BOOLEAN")
MUTATIONS = {
    "nulls_le_rows": lambda df: df.assign(null_count=df["row_count"] + 1),
    "quantiles_ordered": lambda df: df.assign(p05=df["p95"] + 1),
    "column_in_schema": lambda df: df.assign(extra=1),
    "unique": lambda df: pd.concat([df, df.iloc[:1]]),
    "null_pct_matches_counts": lambda df: at(df, lambda d: d["null_count"] == 0, null_pct=0.9),
    "one_row_count_per_partition": lambda df: at(
        df, lambda d: d.index == 0, row_count=df["row_count"].iloc[0] + 1
    ),
    "quantiles_only_numeric": lambda df: at(
        df, lambda d: d["data_type"].isin(NON_NUMERIC), **dict.fromkeys(QUANTILES, 1.0)
    ),
    "ordinal_unique_per_partition": lambda df: at(df, lambda d: d.index == 1, ordinal=1),
    "str_length": lambda df: at(df, lambda d: d.index == 0, data_type=""),
    "distinct_if_non_null": lambda df: at(df, lambda d: d["column_name"] == "id", distinct_count=0),
}


@pytest.mark.parametrize("check", MUTATIONS)
def test_snapshot_schema_rejects_bad_rows(con, check):
    snap = snapshot(con)
    validate(snap)
    with pytest.raises(pa.errors.SchemaErrors) as err:
        validate(MUTATIONS[check](snap))
    assert check in str(err.value.failure_cases["check"].tolist())


def test_store_is_append_only_and_partitioned(con, tmp_path):
    store = SnapshotStore(tmp_path)
    table, day = first_table(con), CFG.start_date
    source = DuckDBSource(con)
    first = collect(source, table, day, day + timedelta(days=1), run_id="r1", snapshot_at=NOW)
    paths = store.append(first)
    assert [p.relative_to(tmp_path).parts[1:3] for p in paths] == [
        (f"table={table}", f"date={day}"),
        (f"table={table}", f"date={day + timedelta(days=1)}"),
    ]
    before = {p: p.read_bytes() for p in paths}
    with pytest.raises(FileExistsError):
        store.append(first)
    assert {p: p.read_bytes() for p in paths} == before
    store.append(collect(source, table, day, day, run_id="r2", snapshot_at=NOW))
    rows = store.read(table)
    assert len(rows) == 3 * len(first) // 2
    assert rows["snapshot_at"].notna().all()
    assert set(rows["run_id"]) == {"r1", "r2"}


def test_append_is_all_or_nothing(con, tmp_path):
    store = SnapshotStore(tmp_path)
    table, day = first_table(con), CFG.start_date
    source = DuckDBSource(con)
    store.append(collect(source, table, day + timedelta(days=1), day + timedelta(days=1),
                         run_id="r1", snapshot_at=NOW))  # fmt: skip
    two_days = collect(source, table, day, day + timedelta(days=1), run_id="r1", snapshot_at=NOW)
    with pytest.raises(FileExistsError):
        store.append(two_days)
    assert not (store.snapshots / f"table={table}" / f"date={day}").exists()

    real_write = store_module.pq.write_table
    calls = []

    def fail_second(table_, where):
        calls.append(where)
        if len(calls) == 2:
            raise OSError("disk full")
        real_write(table_, where)

    two_new = collect(source, table, day + timedelta(days=5), day + timedelta(days=6),
                      run_id="r2", snapshot_at=NOW)  # fmt: skip
    with (
        mock.patch.object(store_module.pq, "write_table", fail_second),
        pytest.raises(OSError, match="disk full"),
    ):
        store.append(two_new)
    assert list(store.snapshots.rglob("*.tmp")) == []
    assert set(store.read(table)["run_id"]) == {"r1"}
    store.append(two_new)
    assert set(store.read(table)["run_id"]) == {"r1", "r2"}


class FakeSnowflake:
    """Stands in for a snowflake.connector connection: records SQL, returns canned rows."""

    def __init__(self):
        self.sql = []

    def cursor(self):
        return self

    def execute(self, sql):
        self.sql.append(sql)
        return self

    def fetchall(self):
        sql = self.sql[-1]
        if "information_schema.tables" in sql:
            return [("ORDERS",)]
        if "information_schema.columns" in sql:
            return [("EVENT_DATE", "DATE", "NO", 1), ("AMOUNT", "NUMBER", "YES", 2)]
        return [(date(2025, 1, 1), 4, 4, 1, 3, 3, 1.0, 2.0, 3.0, 4.0, 5.0)]

    def close(self):
        pass


def test_snowflake_adapter_with_mocked_connection():
    conn = FakeSnowflake()
    source = SnowflakeSource(conn, "PUBLIC")
    assert source.tables() == ["ORDERS"]
    day = date(2025, 1, 1)
    snap = collect(source, "ORDERS", day, day, run_id="r", snapshot_at=NOW)
    profile_sql = conn.sql[-1]
    assert '"PUBLIC"."ORDERS"' in profile_sql
    assert "GROUP BY 1" in profile_sql, "upper-case EVENT_DATE is found as the date column"
    assert "BETWEEN CAST('2025-01-01' AS DATE)" in profile_sql
    assert 'percentile_cont(0.5) WITHIN GROUP (ORDER BY CAST("AMOUNT" AS DOUBLE PRECISION))' in (
        profile_sql
    )
    assert "table_schema = 'PUBLIC'" in conn.sql[0]
    amount = snap.set_index("column_name").loc["AMOUNT"]
    assert (amount.row_count, amount.null_count, amount.distinct_count) == (4, 1, 3)
    assert amount.p50 == 3.0
    assert not snap.set_index("column_name").loc["EVENT_DATE"].nullable
