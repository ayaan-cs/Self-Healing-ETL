"""Every anomaly type is injected, and its label matches what is in the warehouse."""

import math
from datetime import timedelta
from statistics import mean, median

import pyarrow as pa
import pyarrow.compute as pc
import pytest
from conftest import CFG, daily_counts, table_columns

from anomaly_detector.generator.anomalies import ANOMALY_TYPES
from anomaly_detector.generator.tables import ARROW_TYPES
from anomaly_detector.generator.warehouse import plan


def of_type(labels, kind):
    found = [a for a in labels if a["type"] == kind]
    assert found, f"no {kind} injected"
    return found


def history(con, table):
    return con.execute(
        "SELECT column_name, data_type, ordinal_position, valid_from, valid_to "
        "FROM meta.schema_history WHERE table_name = ? ORDER BY ordinal_position, valid_from",
        [table],
    ).fetchall()


def test_every_type_injected_with_complete_labels(labels):
    assert {a["type"] for a in labels} == set(ANOMALY_TYPES)
    assert len({a["anomaly_id"] for a in labels}) == len(labels)
    for a in labels:
        assert CFG.start_date + timedelta(CFG.warmup_days) <= a["start_date"] <= a["end_date"]
        assert a["end_date"] <= CFG.end_date
        if a["type"].startswith("column_"):
            assert a["end_date"] == CFG.end_date
        if a["type"] not in ("row_drop", "row_spike"):
            assert a["column"]


def test_label_files_agree(warehouse, labels):
    import pyarrow.parquet as pq

    table = pq.read_table(warehouse / "labels" / "anomalies.parquet")
    assert table.column("anomaly_id").to_pylist() == [a["anomaly_id"] for a in labels]
    assert table.column("start_date").to_pylist() == [a["start_date"] for a in labels]


@pytest.mark.parametrize("kind", ["row_drop", "row_spike"])
def test_volume_anomalies(con, labels, holiday_dates, kind):
    for a in of_type(labels, kind):
        counts = daily_counts(con, a["table"])
        windows = [
            b for b in labels if b["table"] == a["table"] and b["type"] in ("row_drop", "row_spike")
        ]
        clean = {
            d: n
            for d, n in counts.items()
            if d not in holiday_dates
            and not any(b["start_date"] <= d <= b["end_date"] for b in windows)
        }
        d = a["start_date"]
        while d <= a["end_date"]:
            weeks = (-4, -3, -2, -1, 1, 2, 3, 4)
            peers = [clean[p] for k in weeks if (p := d + timedelta(weeks=k)) in clean]
            ratio = counts[d] / median(peers)
            if kind == "row_drop":
                assert ratio < 0.65, (a, d, ratio)
                assert abs(ratio - a["magnitude"]) < 0.2, (a, d, ratio)
            else:
                assert ratio > 1.6, (a, d, ratio)
                assert abs(ratio / a["magnitude"] - 1) < 0.3, (a, d, ratio)
            d += timedelta(days=1)


def window_and_before(con, a, expr):
    """`expr` aggregated over the window and over the 14 days before it."""
    q = f"SELECT {expr}, count(*) FROM {a['table']} WHERE event_date BETWEEN ? AND ?"
    inside = con.execute(q, [a["start_date"], a["end_date"]]).fetchone()
    before = con.execute(
        q, [a["start_date"] - timedelta(14), a["start_date"] - timedelta(1)]
    ).fetchone()
    return inside, before


def test_null_spikes(con, labels):
    for a in of_type(labels, "null_spike"):
        expr = f"avg(CASE WHEN {a['column']} IS NULL THEN 1.0 ELSE 0.0 END)"
        (rate, n), (base_rate, _) = window_and_before(con, a, expr)
        m = a["magnitude"]
        assert abs(rate - m) < 4 * math.sqrt(m * (1 - m) / n) + 0.01, (a, rate)
        assert base_rate < 0.1, (a, base_rate)


def test_distribution_shifts(con, labels, manifest):
    kinds = {(s["name"], c["name"]): c["kind"] for s in manifest["tables"] for c in s["columns"]}
    for a in of_type(labels, "distribution_shift"):
        # Small Poisson counts have discrete medians, so compare their means instead.
        agg = "avg" if kinds[(a["table"], a["column"])] == "count" else "median"
        (inside, _), (before, _) = window_and_before(con, a, f"{agg}({a['column']})")
        ratio = inside / before
        m = a["magnitude"]
        assert (ratio > 1.2) if m > 1 else (ratio < 0.8), (a, ratio)
        assert abs(ratio / m - 1) < 0.35, (a, ratio)


def test_column_added(con, labels):
    for a in of_type(labels, "column_added"):
        assert table_columns(con, a["table"])[a["column"]] == a["new_type"]
        (non_null_after, _), (non_null_before, _) = window_and_before(
            con, a, f"count({a['column']})"
        )
        before_all = con.execute(
            f"SELECT count({a['column']}) FROM {a['table']} WHERE event_date < ?",
            [a["start_date"]],
        ).fetchone()[0]
        assert before_all == 0
        assert non_null_before == 0
        assert non_null_after > 0
        versions = [h for h in history(con, a["table"]) if h[0] == a["column"]]
        assert versions == [(a["column"], a["new_type"], versions[0][2], a["start_date"], None)]


def test_column_removed(con, labels):
    for a in of_type(labels, "column_removed"):
        assert a["old_name"] not in table_columns(con, a["table"])
        versions = [h for h in history(con, a["table"]) if h[0] == a["old_name"]]
        assert len(versions) == 1
        assert versions[0][1] == a["old_type"]
        assert versions[0][4] == a["start_date"] - timedelta(1)


def test_removed_columns_keep_pre_removal_values_in_archive(con, labels):
    _, _, _, raw_tables = plan(CFG)
    by_table = {spec.name: raw for spec, _, raw in raw_tables}
    for a in of_type(labels, "column_removed"):
        raw = by_table[a["table"]]
        before = pc.less(raw.column("event_date"), pa.scalar(a["start_date"]))
        expected = pc.if_else(before, raw.column(a["old_name"]), None).combine_chunks()
        stored = con.sql(
            f"SELECT {a['old_name']} FROM archive.{a['table']} ORDER BY id"
        ).to_arrow_table()
        assert stored.column(0).combine_chunks().equals(expected), a
        assert pc.count(expected).as_py() > 0


def test_column_retyped(con, labels):
    for a in of_type(labels, "column_retyped"):
        assert table_columns(con, a["table"])[a["column"]] == a["new_type"]
        versions = [h for h in history(con, a["table"]) if h[0] == a["column"]]
        assert [(v[1], v[3]) for v in versions[1:]] == [(a["new_type"], a["start_date"])]
        assert versions[0][1] == a["old_type"]
        assert versions[0][4] == a["start_date"] - timedelta(1)


def test_column_renamed(con, labels):
    for a in of_type(labels, "column_renamed"):
        cols = table_columns(con, a["table"])
        assert a["new_name"] in cols
        assert a["old_name"] not in cols
        assert a["column"] == a["new_name"]
        old, new = [h for h in history(con, a["table"]) if h[0] in (a["old_name"], a["new_name"])]
        assert old[0] == a["old_name"]
        assert new[0] == a["new_name"]
        assert old[2] == new[2], "rename keeps the column slot"
        assert old[4] == a["start_date"] - timedelta(1)
        assert new[3] == a["start_date"]


def test_renames_and_retypes_preserve_data(con, labels):
    """The final table holds the raw data under the new name / cast to the new type."""
    _, _, _, raw_tables = plan(CFG)
    by_table = {spec.name: raw for spec, _, raw in raw_tables}
    checked = 0
    for a in labels:
        if a["type"] not in ("column_renamed", "column_retyped"):
            continue
        raw = by_table[a["table"]].column(a["old_name"] or a["column"])
        if a["type"] == "column_retyped":
            raw = raw.cast(ARROW_TYPES[a["new_type"]])
        stored = con.sql(f"SELECT {a['column']} FROM {a['table']} ORDER BY id").to_arrow_table()
        assert stored.column(0).combine_chunks().equals(raw.combine_chunks()), a
        assert pc.count(raw).as_py() > 0
        checked += 1
    assert checked >= 2


def test_column_anomalies_do_not_share_columns(labels):
    keys = [(a["table"], a["old_name"] or a["column"]) for a in labels if a["column"]]
    assert len(keys) == len(set(keys))


def test_untouched_columns_keep_base_null_rate(con, manifest, labels):
    touched = {(a["table"], a["old_name"] or a["column"]) for a in labels if a["column"]}
    for spec in manifest["tables"]:
        for col in spec["columns"]:
            if (spec["name"], col["name"]) in touched:
                continue
            rate, n = con.execute(
                f"SELECT avg(CASE WHEN {col['name']} IS NULL THEN 1.0 ELSE 0.0 END), count(*) "
                f"FROM {spec['name']}"
            ).fetchone()
            p = col["null_rate"]
            assert abs(rate - p) < 4 * math.sqrt(max(p, 1e-3) * (1 - p) / n) + 1e-3, col
    assert mean(c["null_rate"] for s in manifest["tables"] for c in s["columns"]) < 0.1
