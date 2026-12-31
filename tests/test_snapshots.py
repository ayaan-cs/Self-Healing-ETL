import json
import shutil
from datetime import UTC, date, datetime, timedelta

import duckdb
import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest
from conftest import CFG, daily_counts

from anomaly_detector.generator.warehouse import WAREHOUSE_FILE
from anomaly_detector.snapshots.collector import collect
from anomaly_detector.snapshots.daily import approve_latest, run_daily
from anomaly_detector.snapshots.drift import diff_schema
from anomaly_detector.snapshots.format import validate
from anomaly_detector.snapshots.replay import ReplaySource, evaluate, load_history, replay
from anomaly_detector.snapshots.sources import Column, DuckDBSource, SnowflakeSource
from anomaly_detector.snapshots.store import SnapshotStore

NOW = datetime(2026, 1, 1, tzinfo=UTC)


def first_table(con) -> str:
    return DuckDBSource(con).tables()[0]


@pytest.fixture(scope="module")
def replayed(warehouse, tmp_path_factory):
    store = SnapshotStore(tmp_path_factory.mktemp("replay"))
    found = replay(warehouse, store, CFG.start_date, CFG.end_date)
    return store, found


def test_collect_matches_direct_computation(con):
    table = first_table(con)
    day = CFG.start_date + timedelta(days=10)
    snap = collect(DuckDBSource(con), table, day, day, run_id="r1", snapshot_at=NOW)
    data = con.execute(f"SELECT * FROM {table} WHERE event_date = ?", [day]).df()
    for row in snap.itertuples():
        values = data[row.column_name]
        assert row.row_count == len(data)
        assert row.null_count == values.isna().sum()
        assert row.distinct_count == values.nunique()
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            expected = np.quantile(values.dropna().astype(float), [0.05, 0.5, 0.95])
            assert [row.p05, row.p50, row.p95] == pytest.approx(expected)
        else:
            assert pd.isna(row.p50)


def test_days_without_rows_are_recorded_as_empty(con):
    table = first_table(con)
    day = CFG.end_date + timedelta(days=1)
    snap = collect(DuckDBSource(con), table, day, day, run_id="r1", snapshot_at=NOW)
    assert (snap["row_count"] == 0).all()
    assert snap["null_pct"].isna().all()


def test_table_without_date_column_is_one_partition():
    con = duckdb.connect()
    con.execute("CREATE TABLE t AS SELECT range AS x FROM range(10)")
    day1, day3 = date(2025, 1, 1), date(2025, 1, 3)
    snap = collect(DuckDBSource(con), "t", day1, day3, run_id="r", snapshot_at=NOW)
    assert snap["partition_date"].tolist() == [date(2025, 1, 3)]
    assert snap["row_count"].tolist() == [10]


@pytest.mark.parametrize(
    ("change", "check"),
    [
        (lambda df: df.assign(null_count=df["row_count"] + 1), "nulls_le_rows"),
        (lambda df: df.assign(p05=df["p95"] + 1), "quantiles_ordered"),
        (lambda df: df.assign(extra=1), "column_in_schema"),
        (lambda df: pd.concat([df, df.iloc[:1]]), "unique"),
    ],
)
def test_snapshot_schema_rejects_bad_rows(con, change, check):
    table = first_table(con)
    day = CFG.start_date
    snap = collect(DuckDBSource(con), table, day, day, run_id="r1", snapshot_at=NOW)
    with pytest.raises(pa.errors.SchemaErrors) as err:
        validate(change(snap))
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
    with pytest.raises(FileExistsError):
        store.append(first)
    store.append(collect(source, table, day, day, run_id="r2", snapshot_at=NOW))
    rows = store.read(table)
    assert len(rows) == 3 * len(first) // 2
    assert rows["snapshot_at"].notna().all()
    assert set(rows["run_id"]) == {"r1", "r2"}


def col(name, typ="DOUBLE", ordinal=1):
    return Column(name, typ, True, ordinal)


def stats(null_pct=0.0, p50=10.0, distinct=90):
    return {
        "row_count": 100, "null_count": int(null_pct * 100), "null_pct": null_pct,
        "distinct_count": distinct, "p25": p50 * 0.8, "p50": p50, "p75": p50 * 1.2,
    }  # fmt: skip


def test_diff_reports_added_removed_retyped():
    approved = [col("a", ordinal=1), col("b", "BIGINT", 2), col("c", "VARCHAR", 3)]
    current = [col("a", ordinal=1), col("b", "VARCHAR", 2), col("d", "BOOLEAN", 4)]
    kinds = {(e.kind, e.column, e.certainty) for e in diff_schema("t", approved, current)}
    assert kinds == {
        ("retyped", "b", "certain"),
        ("removed", "c", "certain"),
        ("added", "d", "certain"),
    }


def test_rename_by_ordinal_or_stats_is_possible_not_certain():
    by_slot = diff_schema("t", [col("x", ordinal=2)], [col("totally_new", ordinal=2)])
    assert [(e.kind, e.old_name, e.new_name, e.certainty) for e in by_slot] == [
        ("renamed", "x", "totally_new", "possible")
    ]
    by_stats = diff_schema(
        "t", [col("x", ordinal=2)], [col("y", ordinal=5)], {"x": stats()}, {"y": stats(p50=11)}
    )
    assert [(e.kind, e.evidence) for e in by_stats] == [
        ("renamed", "same type DOUBLE; similar stats")
    ]


def test_no_rename_without_evidence_or_with_different_type():
    unlike = diff_schema(
        "t", [col("x", ordinal=2)], [col("y", ordinal=5)], {"x": stats()}, {"y": stats(p50=50)}
    )
    other_type = diff_schema("t", [col("x", ordinal=2)], [col("y", "BIGINT", ordinal=2)])
    for events in (unlike, other_type):
        assert sorted(e.kind for e in events) == ["added", "removed"]


def test_replay_source_rebuilds_old_names_and_types(con, labels):
    history = load_history(con)
    rename = next(a for a in labels if a["type"] == "column_renamed")
    retype = next(a for a in labels if a["type"] == "column_retyped")
    for a, old, new in [
        (rename, rename["old_name"], rename["new_name"]),
        (retype, (retype["column"], retype["old_type"]), (retype["column"], retype["new_type"])),
    ]:
        before = ReplaySource(con, history, a["start_date"] - timedelta(days=1)).schema(a["table"])
        after = ReplaySource(con, history, a["start_date"]).schema(a["table"])
        key = (lambda c: c.name) if a is rename else (lambda c: (c.name, c.data_type))
        assert old in map(key, before)
        assert new not in map(key, before)
        assert new in map(key, after)
        assert old not in map(key, after)


def test_replay_row_counts_match_warehouse(con, replayed):
    store, _ = replayed
    table = first_table(con)
    rows = store.read(table).drop_duplicates("partition_date")
    assert dict(zip(rows["partition_date"], rows["row_count"], strict=True)) == daily_counts(
        con, table
    )


def test_replay_writes_one_partition_per_table_day(warehouse, replayed):
    store, _ = replayed
    files = list(store.snapshots.glob("table=*/date=*/*.parquet"))
    assert len(files) == CFG.n_tables * CFG.n_days


def test_replay_detects_every_labeled_schema_change(replayed, labels):
    _, found = replayed
    raw = [
        {**a, "start_date": a["start_date"].isoformat(), "end_date": a["end_date"].isoformat()}
        for a in labels
    ]
    report = evaluate(found, raw)
    assert report["missed"] == []
    assert report["false_positives"] == []
    assert all(e.certainty == "possible" for _, e in found if e.kind == "renamed")


def test_replay_only_records_proposals(replayed, labels):
    store, found = replayed
    proposals = store.proposals_list()
    assert len(proposals) == len(found)
    assert {p["status"] for p in proposals} == {"proposed"}


def test_daily_run_detects_drift_but_never_approves(warehouse, tmp_path):
    db = tmp_path / "live.duckdb"
    shutil.copy(warehouse / WAREHOUSE_FILE, db)
    store = SnapshotStore(tmp_path / "store")
    day = CFG.start_date + timedelta(days=5)
    with duckdb.connect(str(db)) as con:
        table = first_table(con)
        source = DuckDBSource(con)
        assert run_daily(source, store, day, "run-1", NOW)[table] is None
        approve_latest(store, table, "alice")
        approved = store.approved_schema(table)
        victim = next(c for c in approved if c.numeric and c.name != "id")
        con.execute(f'ALTER TABLE {table} RENAME COLUMN "{victim.name}" TO zz_new_name')
        con.execute(f"ALTER TABLE {table} ADD COLUMN extra_flag BOOLEAN")
        events = run_daily(source, store, day + timedelta(days=1), "run-2", NOW)[table]
    assert {(e.kind, e.column, e.certainty) for e in events} == {
        ("renamed", "zz_new_name", "possible"),
        ("added", "extra_flag", "certain"),
    }
    assert store.approved_schema(table) == approved
    assert len(store.proposals_list()) == 2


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
    snap = collect(
        source, "ORDERS", date(2025, 1, 1), date(2025, 1, 1),
        run_id="r", snapshot_at=NOW, date_column="EVENT_DATE",
    )  # fmt: skip
    profile_sql = conn.sql[-1]
    assert '"PUBLIC"."ORDERS"' in profile_sql
    assert 'percentile_cont(0.5) WITHIN GROUP (ORDER BY CAST("AMOUNT" AS DOUBLE PRECISION))' in (
        profile_sql
    )
    assert "TABLE_SCHEMA = 'PUBLIC'".lower() in conn.sql[0].lower()
    amount = snap.set_index("column_name").loc["AMOUNT"]
    assert (amount.row_count, amount.null_count, amount.distinct_count) == (4, 1, 3)
    assert amount.p50 == 3.0
    assert snap.set_index("column_name").loc["EVENT_DATE"].nullable == np.False_


def test_cli_replay_writes_eval(warehouse, tmp_path, capsys):
    from anomaly_detector.cli import main

    main(["replay", "--warehouse", str(warehouse), "--store", str(tmp_path)])
    report = json.loads((tmp_path / "eval.json").read_text())
    assert report["overall"]["recall"] == 1.0
    assert "Missed: 0, false positives: 0" in capsys.readouterr().out
