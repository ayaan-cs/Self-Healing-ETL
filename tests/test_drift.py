"""Schema drift: diff rules, the daily run, human approval and the replay evaluation."""

import json
import shutil
from datetime import UTC, date, datetime, timedelta

import duckdb
import pytest
from conftest import CFG, daily_counts

from anomaly_detector.cli import main
from anomaly_detector.generator.config import GeneratorConfig
from anomaly_detector.generator.warehouse import WAREHOUSE_FILE, generate, load_labels
from anomaly_detector.snapshots.daily import approve_schema, run_daily
from anomaly_detector.snapshots.drift import diff_schema
from anomaly_detector.snapshots.replay import ReplaySource, evaluate, load_history, replay
from anomaly_detector.snapshots.sources import Column, DuckDBSource
from anomaly_detector.snapshots.store import SnapshotStore, schema_id

NOW = datetime(2026, 1, 1, tzinfo=UTC)
# Small-config seed whose labels remove one BOOLEAN column and add an unrelated BOOLEAN column
# in the same table on the same day (web_tickets, 2025-04-13).
COLLISION_SEED = 861


def col(name, typ="DOUBLE", ordinal=1):
    return Column(name, typ, True, ordinal)


def stats(null_pct=0.0, p50=10.0, distinct=90):
    return {
        "row_count": 100, "null_count": int(null_pct * 100), "null_pct": null_pct,
        "distinct_count": distinct, "p25": p50 - 2, "p50": p50, "p75": p50 + 2,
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


def test_ordinal_is_rename_evidence_only_for_stable_ordinals():
    approved, current = [col("x", ordinal=2)], [col("totally_new", ordinal=2)]
    stable = diff_schema("t", approved, current, use_ordinals=True)
    assert [(e.kind, e.old_name, e.new_name, e.certainty) for e in stable] == [
        ("renamed", "x", "totally_new", "possible")
    ]
    assert sorted(e.kind for e in diff_schema("t", approved, current)) == ["added", "removed"]


def test_rename_by_stats():
    events = diff_schema(
        "t", [col("x", ordinal=2)], [col("y", ordinal=5)], {"x": stats()}, {"y": stats(p50=11)}
    )
    assert [(e.kind, e.evidence) for e in events] == [
        ("renamed", "same type DOUBLE; similar stats")
    ]


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (stats(), stats(p50=50)),  # quartiles far apart
        (stats(), stats(null_pct=0.5)),  # null rate differs
        (stats(distinct=90), stats(distinct=2)),  # uniqueness differs
        (stats(), {**stats(), "p25": float("nan"), "p50": float("nan"), "p75": float("nan")}),
    ],
)
def test_no_rename_when_stats_differ(old, new):
    events = diff_schema("t", [col("x", ordinal=2)], [col("y", ordinal=5)], {"x": old}, {"y": new})
    assert sorted(e.kind for e in events) == ["added", "removed"]


def test_non_numeric_stats_compare_null_rate_and_uniqueness():
    nan = float("nan")
    flag = {**stats(distinct=2), "p25": nan, "p50": nan, "p75": nan}
    events = diff_schema(
        "t", [col("x", "BOOLEAN", 2)], [col("y", "BOOLEAN", 5)], {"x": flag}, {"y": flag}
    )
    assert [e.kind for e in events] == ["renamed"]


def test_no_rename_across_types():
    events = diff_schema("t", [col("x", ordinal=2)], [col("y", "BIGINT", ordinal=2)],
                         use_ordinals=True)  # fmt: skip
    assert sorted(e.kind for e in events) == ["added", "removed"]


@pytest.fixture
def live(warehouse, tmp_path):
    """A writable copy of the warehouse, a live store and the first table with a baseline."""
    db = tmp_path / "live.duckdb"
    shutil.copy(warehouse / WAREHOUSE_FILE, db)
    store = SnapshotStore(tmp_path / "store")
    day = CFG.start_date + timedelta(days=5)
    with duckdb.connect(str(db)) as con:
        source = DuckDBSource(con)
        table = source.tables()[0]
        sid, drift = run_daily(source, store, day, "run-1", NOW)[table]
        assert drift is None
        assert store.approved_schema(table) is None, "the first run approves nothing"
        approve_schema(store, table, sid, "alice", NOW)
        yield con, source, store, table, day


def test_duckdb_drop_last_and_add_same_type_is_not_a_rename(live):
    con, source, store, table, day = live
    last = store.approved_schema(table)[-1]
    con.execute(f'ALTER TABLE {table} DROP COLUMN "{last.name}"')
    con.execute(f"ALTER TABLE {table} ADD COLUMN unrelated_metric {last.data_type}")
    new_ordinal = {c.name: c.ordinal for c in source.schema(table)}["unrelated_metric"]
    assert new_ordinal == last.ordinal, "DuckDB reuses the dropped column's position"
    _, events = run_daily(source, store, day + timedelta(days=1), "run-2", NOW)[table]
    assert sorted((e.kind, e.column) for e in events) == [
        ("added", "unrelated_metric"),
        ("removed", last.name),
    ]


def test_daily_run_flags_rename_from_stats_and_records_it_once(live):
    con, source, store, table, day = live
    victim = next(c for c in store.approved_schema(table) if c.numeric and c.name != "id")
    con.execute(f'ALTER TABLE {table} RENAME COLUMN "{victim.name}" TO zz_new_name')
    con.execute(f"ALTER TABLE {table} ADD COLUMN extra_flag BOOLEAN")
    for i in (1, 2, 3):
        _, events = run_daily(source, store, day + timedelta(days=i), f"run-{i + 1}", NOW)[table]
    assert {(e.kind, e.column, e.certainty, e.evidence) for e in events} == {
        ("renamed", "zz_new_name", "possible", f"same type {victim.data_type}; similar stats"),
        ("added", "extra_flag", "certain", ""),
    }
    assert len(store.open_proposals(table)) == 2, "three runs, each change recorded once"


def test_approval_names_the_reviewed_schema(live):
    con, source, store, table, day = live
    victim = next(c for c in store.approved_schema(table) if c.numeric and c.name != "id")
    con.execute(f'ALTER TABLE {table} RENAME COLUMN "{victim.name}" TO zz_new_name')
    reviewed, _ = run_daily(source, store, day + timedelta(days=1), "run-2", NOW)[table]
    con.execute(f"ALTER TABLE {table} ADD COLUMN unseen BOOLEAN")
    latest, _ = run_daily(source, store, day + timedelta(days=2), "run-3", NOW)[table]
    assert latest != reviewed

    resolved = approve_schema(store, table, reviewed, "alice", NOW)
    assert len(resolved["approved"]) == 1
    assert len(resolved["superseded"]) == 1
    approved = store.approved_schema(table)
    assert schema_id(approved) == reviewed
    assert "unseen" not in {c.name for c in approved}, "drift after the review stays unapproved"
    assert store.open_proposals(table) == []
    _, events = run_daily(source, store, day + timedelta(days=3), "run-4", NOW)[table]
    assert [(e.kind, e.column) for e in events] == [("added", "unseen")]
    assert len(store.open_proposals(table)) == 1
    with pytest.raises(ValueError, match="no snapshot"):
        approve_schema(store, table, "000000000000", "alice", NOW)


def test_snapshot_cli_never_approves_and_defaults_to_yesterday(warehouse, tmp_path, capsys):
    store_dir = tmp_path / "store"
    db = str(warehouse / WAREHOUSE_FILE)
    main(["snapshot", "--duckdb", db, "--store", str(store_dir), "--run-id", "a"])
    main(["snapshot", "--duckdb", db, "--store", str(store_dir), "--run-id", "b"])
    store = SnapshotStore(store_dir)
    assert not store.approvals.exists()
    yesterday = datetime.now(UTC).date() - timedelta(days=1)
    dates = {p.parent.name for p in store.snapshots.rglob("*.parquet")}
    assert dates == {f"date={yesterday}"}
    assert "no approved schema yet; review it, then approve schema" in capsys.readouterr().out


@pytest.fixture(scope="module")
def replayed(warehouse, tmp_path_factory):
    store = SnapshotStore(tmp_path_factory.mktemp("replay"))
    return store, replay(warehouse, store, CFG.start_date, CFG.end_date)


def test_replay_source_rebuilds_old_names_types_and_removed_data(con, labels):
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


def test_replayed_removed_columns_carry_real_data(replayed, labels):
    store, _ = replayed
    for a in [a for a in labels if a["type"] == "column_removed"]:
        rows = store.read(a["table"])
        last = rows[(rows["column_name"] == a["old_name"])
                    & (rows["partition_date"] == a["start_date"] - timedelta(days=1))]  # fmt: skip
        assert len(last) == 1
        assert last["null_pct"].iloc[0] < 0.5
        assert last["distinct_count"].iloc[0] > 0


def test_replay_row_counts_match_warehouse(con, replayed):
    store, _ = replayed
    table = DuckDBSource(con).tables()[0]
    rows = store.read(table).drop_duplicates("partition_date")
    assert dict(zip(rows["partition_date"], rows["row_count"], strict=True)) == daily_counts(
        con, table
    )


def test_replay_writes_one_partition_per_table_day(replayed):
    store, _ = replayed
    files = list(store.snapshots.glob("table=*/date=*/*.parquet"))
    assert len(files) == CFG.n_tables * CFG.n_days


def raw_labels(labels):
    return [
        {**a, "start_date": a["start_date"].isoformat(), "end_date": a["end_date"].isoformat()}
        for a in labels
    ]


def test_replay_detects_labeled_schema_changes(replayed, labels):
    _, found = replayed
    report = evaluate(found, raw_labels(labels))
    assert report["missed"] == []
    assert report["false_positives"] == []
    assert all(e.certainty == "possible" for _, e in found if e.kind == "renamed")
    assert not any("ordinal" in e.evidence for _, e in found)


def test_replay_store_is_fenced_from_live_use(warehouse, replayed, tmp_path):
    store, found = replayed
    assert store.is_replay()
    assert {p["status"] for p in store.open_proposals()} == set()
    assert len(store.proposals_list()) == len(found)
    with (
        duckdb.connect(str(warehouse / WAREHOUSE_FILE), read_only=True) as con,
        pytest.raises(ValueError, match="replay store"),
    ):
        run_daily(DuckDBSource(con), store, CFG.start_date, "live-1", NOW)
    with pytest.raises(ValueError, match="replay store"):
        approve_schema(store, store.tables()[0], "x", "alice", NOW)
    live = SnapshotStore(tmp_path / "live")
    live.approve("t", [col("a")], "alice", NOW)
    with pytest.raises(ValueError, match="not a replay store"):
        replay(warehouse, live, CFG.start_date, CFG.end_date)


def test_same_day_same_type_remove_and_add_is_a_false_rename(tmp_path):
    """Known weakness, pinned so a change in behaviour is noticed: two unrelated BOOLEAN
    columns have similar null rate and uniqueness, so the pair is reported as a rename."""
    cfg = GeneratorConfig(seed=COLLISION_SEED)
    generate(cfg, tmp_path / "wh")
    found = replay(tmp_path / "wh", SnapshotStore(tmp_path / "store"), cfg.start_date,
                   cfg.end_date)  # fmt: skip
    report = evaluate(found, load_labels(tmp_path / "wh"))
    day = "2025-04-13"
    assert report["false_positives"] == [
        {
            "table": "web_tickets",
            "kind": "renamed",
            "columns": ["is_promo", "is_test_v2"],
            "day": day,
        }
    ]
    assert sorted((m["kind"], m["columns"][0]) for m in report["missed"]) == [
        ("added", "is_test_v2"),
        ("removed", "is_promo"),
    ]
    assert report["per_kind"]["renamed"]["precision"] == 0.5


def test_cli_replay_writes_eval(warehouse, tmp_path, capsys):
    main(["replay", "--warehouse", str(warehouse), "--store", str(tmp_path / "r")])
    report = json.loads((tmp_path / "r" / "eval.json").read_text())
    assert report["overall"]["recall"] == 1.0
    assert "Missed: 0, false positives: 0" in capsys.readouterr().out


def test_proposal_dedup_keys_on_the_change(tmp_path):
    store = SnapshotStore(tmp_path)
    e = diff_schema("t", [col("a")], [col("a"), col("b", ordinal=2)])
    assert len(store.record_proposals("t", e, date(2025, 1, 1), "r1", "s1")) == 1
    assert store.record_proposals("t", e, date(2025, 1, 2), "r2", "s1") == []
    assert len(store.open_proposals("t")) == 1
