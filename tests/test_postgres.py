"""Postgres source tests. Set POSTGRES_TEST_DSN to a database the tests may create tables in."""

import os
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from conftest import CFG

from anomaly_detector.snapshots.collector import collect
from anomaly_detector.snapshots.daily import approve_schema, run_daily
from anomaly_detector.snapshots.sources import DuckDBSource, PostgresSource
from anomaly_detector.snapshots.store import SnapshotStore

DSN = os.environ.get("POSTGRES_TEST_DSN")
NOW = datetime(2026, 1, 1, tzinfo=UTC)
PG_TYPES = {"DOUBLE": "DOUBLE PRECISION"}


def _connect():
    if not DSN:
        return None
    try:
        return psycopg.connect(DSN, autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        return None


pytestmark = pytest.mark.skipif(_connect() is None, reason="POSTGRES_TEST_DSN not reachable")


@pytest.fixture
def pg(con):
    """Copies the first two weeks of one warehouse table into Postgres schema snapshot_test."""
    table = DuckDBSource(con).tables()[0]
    columns = DuckDBSource(con).schema(table)
    end = CFG.start_date + timedelta(days=13)
    rows = con.execute(f"SELECT * FROM {table} WHERE event_date <= ? ORDER BY id", [end]).fetchall()
    with _connect() as conn:
        conn.execute("DROP SCHEMA IF EXISTS snapshot_test CASCADE")
        conn.execute("CREATE SCHEMA snapshot_test")
        ddl = ", ".join(f'"{c.name}" {PG_TYPES.get(c.data_type, c.data_type)}' for c in columns)
        conn.execute(f"CREATE TABLE snapshot_test.{table} ({ddl})")
        with conn.cursor() as cur, cur.copy(f"COPY snapshot_test.{table} FROM STDIN") as copy:
            for row in rows:
                copy.write_row(row)
        yield conn, table, end
        conn.execute("DROP SCHEMA snapshot_test CASCADE")


def test_postgres_profile_matches_duckdb(con, pg):
    conn, table, end = pg
    start = CFG.start_date
    duck = collect(DuckDBSource(con), table, start, end, run_id="d", snapshot_at=NOW)
    post = collect(
        PostgresSource(conn, "snapshot_test"), table, start, end, run_id="p", snapshot_at=NOW
    )
    assert post["data_type"].isin(["bigint", "double precision", "character varying", "boolean",
                                   "date", "timestamp without time zone"]).all()  # fmt: skip
    for key in ["row_count", "null_count", "distinct_count", "column_name", "ordinal"]:
        assert post[key].tolist() == duck[key].tolist()
    for q in ["p05", "p25", "p50", "p75", "p95"]:
        assert post[q].tolist() == pytest.approx(duck[q].tolist(), nan_ok=True)


@pytest.fixture
def baseline(pg, tmp_path):
    conn, table, end = pg
    source = PostgresSource(conn, "snapshot_test")
    store = SnapshotStore(tmp_path)
    sid, _ = run_daily(source, store, end - timedelta(days=1), "run-1", NOW)[table]
    approve_schema(store, table, sid, "alice", NOW)
    return conn, source, store, table, end


def test_postgres_daily_run_flags_rename_with_ordinal_evidence(baseline):
    conn, source, store, table, end = baseline
    victim = next(c for c in store.approved_schema(table) if c.name not in ("id", "event_date"))
    conn.execute(f'ALTER TABLE snapshot_test.{table} RENAME COLUMN "{victim.name}" TO renamed_x')
    _, events = run_daily(source, store, end, "run-2", NOW)[table]
    assert [(e.kind, e.old_name, e.new_name, e.certainty) for e in events] == [
        ("renamed", victim.name, "renamed_x", "possible")
    ]
    assert "same ordinal position" in events[0].evidence


def test_postgres_never_reuses_a_dropped_ordinal(baseline):
    conn, source, store, table, end = baseline
    last = store.approved_schema(table)[-1]
    conn.execute(f'ALTER TABLE snapshot_test.{table} DROP COLUMN "{last.name}"')
    pg_type = PG_TYPES.get(last.data_type, last.data_type)
    conn.execute(f"ALTER TABLE snapshot_test.{table} ADD COLUMN unrelated {pg_type}")
    assert {c.name: c.ordinal for c in source.schema(table)}["unrelated"] > last.ordinal
    _, events = run_daily(source, store, end, "run-2", NOW)[table]
    assert sorted((e.kind, e.column) for e in events) == [
        ("added", "unrelated"),
        ("removed", last.name),
    ]
