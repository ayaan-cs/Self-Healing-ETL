from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from conftest import CFG

from anomaly_detector.anomaly.detect import alerts_from, record_alerts, score_store
from anomaly_detector.anomaly.evaluate import (
    Label,
    fit_calibration,
    match,
    positives,
    report,
    windowed_labels,
)
from anomaly_detector.anomaly.iforest import score_table, table_features
from anomaly_detector.anomaly.stl import StlConfig, scale_floor, score_series
from anomaly_detector.anomaly.thresholds import Thresholds
from anomaly_detector.cli import main
from anomaly_detector.generator.warehouse import load_labels
from anomaly_detector.snapshots.replay import replay
from anomaly_detector.snapshots.store import SnapshotStore

START = pd.Timestamp("2025-01-01")
WEEKLY = np.array([0.0, 0.05, 0.03, 0.02, 0.04, -0.5, -0.6])


def weekly_series(n=200, noise=0.05, seed=0, start=START):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=n, freq="D")
    y = 7 + 0.001 * np.arange(n) + WEEKLY[idx.day_of_week] + rng.normal(0, noise, n)
    return pd.Series(y, index=idx)


def z_on(scored, day):
    return scored.set_index("day").loc[day, "z"]


def test_spike_scores_high_and_clean_days_stay_quiet():
    s = weekly_series()
    spike = date(2025, 5, 1)
    s[pd.Timestamp(spike)] += np.log(3)
    scored = score_series(s, "rows", set())
    live = scored[~scored["suppressed"]]
    assert z_on(scored, spike) > 10
    assert (live.loc[live["day"] != spike, "z"].abs() < 5).all()


def test_scores_are_causal():
    s = weekly_series()
    cut = 120
    changed = s.copy()
    changed.iloc[cut:] += 5
    a, b = score_series(s, "rows", set()), score_series(changed, "rows", set())
    before = a["day"] < s.index[cut].date()
    pd.testing.assert_frame_equal(a[before], b[before])


def test_warm_up_suppresses_until_enough_forecast_errors():
    scored = score_series(weekly_series(), "rows", set(), StlConfig(min_history=14, min_errors=14))
    assert scored["suppressed"].iloc[:14].all()
    assert not scored["suppressed"].iloc[14:].any()
    assert scored["day"].iloc[0] == (START + pd.Timedelta(days=14)).date()


def test_holiday_in_warm_up_delays_alerts_by_one_day_not_a_week():
    s = weekly_series()
    holiday = (START + pd.Timedelta(days=19)).date()
    scored = score_series(s, "rows", {holiday}).set_index("day")
    live = scored.index[~scored["suppressed"]]
    assert live[0] == (START + pd.Timedelta(days=29)).date()


def test_holiday_offset_is_learned_and_first_holiday_suppressed():
    s = weekly_series(300)
    hols = [date(2025, m, 15) for m in (3, 5, 7, 9)]
    for h in hols:
        s[pd.Timestamp(h)] += np.log(0.4)
    with_h = score_series(s, "rows", set(hols)).set_index("day")
    without = score_series(s, "rows", set(hols), StlConfig(holiday_handling=False)).set_index("day")
    assert with_h.loc[hols[0], "suppressed"]
    assert not with_h.loc[hols[1:], "suppressed"].any()
    assert (with_h.loc[hols[1:], "z"].abs() < 3).all()
    assert (without.loc[hols, "z"] < -5).all()
    assert not without.loc[hols, "suppressed"].any()


def test_yearly_seasonality_learns_a_recurring_december_bump():
    n = 1100
    idx = pd.date_range(START, periods=n, freq="D")
    rng = np.random.default_rng(1)
    bump = np.where((idx.month == 12) & (idx.day >= 10), 0.4, 0.0)
    s = pd.Series(7 + bump + WEEKLY[idx.day_of_week] + rng.normal(0, 0.03, n), index=idx)
    yearly = score_series(s, "rows", set(), StlConfig(yearly_min_history=730, refit_every=14))
    weekly = score_series(s, "rows", set(), StlConfig(yearly_min_history=10**6, refit_every=14))
    third_december = pd.Timestamp("2027-12-01").date()
    alerts_y = (yearly.loc[yearly["day"] >= third_december, "z"].abs() >= 4).sum()
    alerts_w = (weekly.loc[weekly["day"] >= third_december, "z"].abs() >= 4).sum()
    assert alerts_y < alerts_w


def test_integer_quantile_flips_never_reach_the_default_threshold():
    rng = np.random.default_rng(2)
    idx = pd.date_range(START, periods=150, freq="D")
    s = pd.Series(np.where(rng.random(150) < 0.75, 2.0, 1.0), index=idx)
    assert scale_floor("p50", s.to_numpy()) == pytest.approx(0.5, abs=1e-6)
    scored = score_series(s, "p50", set())
    assert scored.loc[~scored["suppressed"], "z"].abs().max() < Thresholds().quantiles


def test_mostly_constant_window_does_not_break_the_forecast():
    idx = pd.date_range(START, periods=120, freq="D")
    s = pd.Series(8.0, index=idx)
    s.iloc[[30, 59, 65, 80]] = 9.0
    scored = score_series(s, "p50", set())
    assert scored["expected"].between(7, 10).all()
    assert (scored.loc[~scored["suppressed"], "z"].abs() < Thresholds().quantiles).all()


def test_persistent_level_shift_is_rebaselined():
    s = weekly_series(250)
    s.iloc[100:] += 1.0
    scored = score_series(s, "rows", set()).set_index("day")
    shift_day = s.index[100].date()
    assert scored.loc[shift_day, "z"] > 10
    late = scored.loc[s.index[100 + 14 + 21].date() :, "z"]
    assert (late.abs() < 5).all()


def test_column_scale_grows_on_low_row_days():
    s = weekly_series(150, seed=3)
    counts = pd.Series(np.where(s.index.day_of_week >= 5, 100.0, 1600.0), index=s.index)
    scored = score_series(s, "null_pct", set(), counts=counts)
    live = scored[~scored["suppressed"]].assign(
        wd=lambda d: pd.to_datetime(d["day"]).dt.day_of_week
    )
    ratio = live[live["wd"] >= 5]["scale"].mean() / live[live["wd"] < 5]["scale"].mean()
    assert ratio == pytest.approx(4.0, rel=0.05)


def test_isolation_forest_scores_a_multivariate_shift_higher():
    rng = np.random.default_rng(4)
    days = [date(2025, 1, 1) + timedelta(d) for d in range(120)]
    rows = []
    for d in days:
        bump = 6.0 if d == days[100] else 0.0
        rows.append(("rows", "", d, rng.normal(0, 1)))
        for c in "abcde":
            rows.append(("null_pct", c, d, rng.normal(0, 1) + bump))
            rows.append(("p50", c, d, rng.normal(0, 1) + bump))
    scores = pd.DataFrame(rows, columns=["metric", "column", "day", "z"]).assign(holiday=False)
    if_scores = score_table(table_features(scores))
    assert if_scores.idxmax() == days[100]


def _scores(rows):
    cols = ["table", "day", "family", "metric", "column", "z", "suppressed", "holiday", "if_score"]
    return pd.DataFrame(rows, columns=cols)


def test_matching_types_echo_and_false_alerts():
    d = date(2025, 3, 1)
    labels = [
        Label("a1", "t", "row_drop", d, d + timedelta(1), ""),
        Label("a2", "t", "null_spike", d, d, "c"),
    ]
    scores = _scores(
        [
            ("t", d, "rows", "rows", "", -9.0, False, False, 0.4),  # drop: tp
            ("t", d + timedelta(1), "rows", "rows", "", 9.0, False, False, 0.4),  # wrong sign: fp
            ("t", d, "nulls", "null_pct", "c", 9.0, False, False, 0.4),  # tp
            ("t", d, "nulls", "null_pct", "other", 9.0, False, False, 0.4),  # wrong column: fp
            ("t", d + timedelta(3), "nulls", "null_pct", "c", 9.0, False, False, 0.4),  # echo
            ("t", d + timedelta(30), "quantiles", "p50", "c", 9.0, False, False, 0.4),  # fp
            ("t", d + timedelta(31), "quantiles", "p50", "c", 9.0, True, False, 0.4),  # suppressed
        ]
    )
    out = match(alerts_from(scores, Thresholds()), labels)
    assert out["outcome"].tolist() == ["tp", "fp", "tp", "fp", "echo", "fp"]
    r = report(scores, labels, Thresholds())
    assert r["per_type"]["row_drop"]["recall_stl"] == 1.0
    assert r["per_type"]["row_drop"]["ttd_days_median"] == 0.0
    assert r["overall"]["false"] == 3


def test_iforest_alerts_count_against_any_windowed_label_on_the_table():
    d = date(2025, 3, 1)
    labels = [Label("a1", "t", "distribution_shift", d, d + timedelta(2), "c")]
    scores = _scores(
        [
            ("t", d + timedelta(1), "rows", "rows", "", 0.0, False, False, 0.9),
            ("t", d + timedelta(20), "rows", "rows", "", 0.0, False, False, 0.9),
            ("t", d + timedelta(21), "rows", "rows", "", 0.0, False, True, 0.9),  # holiday
        ]
    )
    out = match(alerts_from(scores, Thresholds()), labels)
    assert out["outcome"].tolist() == ["tp", "fp"]
    r = report(scores, labels, Thresholds())
    assert r["per_type"]["distribution_shift"]["recall_iforest"] == 1.0
    assert r["per_type"]["distribution_shift"]["ttd_days_median"] == 1.0


def test_calibration_is_monotone_in_abs_z():
    d = date(2025, 3, 1)
    rows = [
        ("t", d + timedelta(i), "nulls", "null_pct", "c", float(i % 7), False, False, 0.0)
        for i in range(200)
    ]
    labels = [
        Label(f"a{i}", "t", "null_spike", d + timedelta(i), d + timedelta(i), "c")
        for i in range(200)
        if i % 7 >= 5
    ]
    pos = positives(_scores(rows), labels)
    model = fit_calibration(pos)["nulls"]
    p = model.predict_proba(np.log1p(np.array([[0.0], [3.0], [6.0]])))[:, 1]
    assert p[0] < p[1] < p[2]


@pytest.fixture(scope="module")
def replayed_store(warehouse, tmp_path_factory):
    store = SnapshotStore(tmp_path_factory.mktemp("replay3"))
    replay(warehouse, store, CFG.start_date, CFG.end_date)
    return store


def test_detect_on_replayed_warehouse_finds_windowed_anomalies(warehouse, replayed_store):
    scores = score_store(replayed_store.root, workers=2)
    labels = windowed_labels(load_labels(warehouse))
    r = report(scores, labels, Thresholds())
    assert r["overall"]["recall_any"] >= 0.8
    assert set(scores["family"]) == {"rows", "nulls", "quantiles"}


def test_cli_detect_records_proposed_alerts_without_overwriting(replayed_store, capsys):
    args = ["detect", "--store", str(replayed_store.root), "--run-id", "detect-t1"]
    main(args)
    path = replayed_store.root / "anomaly" / "alerts-detect-t1.parquet"
    alerts = pd.read_parquet(path)
    assert len(alerts) > 0
    assert set(alerts["status"]) == {"proposed"}
    assert "nothing acted on" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        record_alerts(replayed_store, alerts, "detect-t1")
