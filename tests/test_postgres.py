"""Postgres source tests. Set POSTGRES_TEST_DSN to a database the tests may create tables in."""

import os
from datetime import UTC, datetime, timedelta

import psycopg
import pytest
from conftest import CFG

from anomaly_detector.snapshots.collector import collect
from anomaly_detector.snapshots.daily import approve_latest, run_daily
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


def test_postgres_daily_run_flags_rename(pg, tmp_path):
    conn, table, end = pg
    source = PostgresSource(conn, "snapshot_test")
    store = SnapshotStore(tmp_path)
    run_daily(source, store, end - timedelta(days=1), "run-1", NOW)
    approve_latest(store, table, "alice")
    victim = next(c for c in store.approved_schema(table) if c.name not in ("id", "event_date"))
    conn.execute(f'ALTER TABLE snapshot_test.{table} RENAME COLUMN "{victim.name}" TO renamed_x')
    events = run_daily(source, store, end, "run-2", NOW)[table]
    assert [(e.kind, e.old_name, e.new_name, e.certainty) for e in events] == [
        ("renamed", victim.name, "renamed_x", "possible")
    ]
