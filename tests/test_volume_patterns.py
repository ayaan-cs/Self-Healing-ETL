"""Seasonality, holiday effect and trend in daily row volumes."""

from datetime import timedelta
from statistics import mean, median

import holidays
from conftest import CFG, daily_counts


def clean_counts(con, table, labels, holiday_dates):
    """Daily counts excluding holidays and labeled row anomalies."""
    windows = [a for a in labels if a["table"] == table and a["type"] in ("row_drop", "row_spike")]
    return {
        d: n
        for d, n in daily_counts(con, table).items()
        if d not in holiday_dates
        and not any(a["start_date"] <= d <= a["end_date"] for a in windows)
    }


def test_weekly_seasonality(con, labels, manifest, holiday_dates):
    for spec in manifest["tables"]:
        counts = clean_counts(con, spec["name"], labels, holiday_dates)
        weekday = mean(n for d, n in counts.items() if d.weekday() < 5)
        weekend = mean(n for d, n in counts.items() if d.weekday() >= 5)
        if spec["weekly"][5] < 1:
            assert weekend < 0.75 * weekday, spec["name"]
        else:
            assert weekend > 1.1 * weekday, spec["name"]


def test_holiday_effect(con, labels, manifest, holiday_dates):
    assert holiday_dates, "default config should cover at least one holiday"
    for spec in manifest["tables"]:
        counts = daily_counts(con, spec["name"])
        clean = clean_counts(con, spec["name"], labels, holiday_dates)
        ratios = []
        for h in holiday_dates:
            # Same weekday in the surrounding weeks, so seasonality cancels out.
            peers = [
                clean[d] for k in (-3, -2, -1, 1, 2, 3) if (d := h + timedelta(weeks=k)) in clean
            ]
            ratios.append(counts[h] / median(peers))
        multiplier = spec["holiday_multiplier"]
        # Every holiday moves in the expected direction; the typical size matches the spec.
        if multiplier < 1:
            assert max(ratios) < 0.85, (spec["name"], ratios)
        else:
            assert min(ratios) > 1.0, (spec["name"], ratios)
        assert abs(median(ratios) / multiplier - 1) < 0.15, (spec["name"], ratios)


def test_holiday_labels_match_holidays_library(holiday_dates):
    expected = {
        d
        for d in holidays.country_holidays("US", years=[CFG.start_date.year])
        if CFG.start_date <= d <= CFG.end_date
    }
    assert holiday_dates == expected


def test_anomaly_windows_avoid_holidays(labels, holiday_dates):
    windowed = [a for a in labels if not a["type"].startswith("column_")]
    for a in windowed:
        assert not any(a["start_date"] <= h <= a["end_date"] for h in holiday_dates), a


def test_growth_trend_follows_spec(con, labels, manifest, holiday_dates):
    for spec in manifest["tables"]:
        counts = clean_counts(con, spec["name"], labels, holiday_dates)
        days = sorted(counts)
        early = mean(counts[d] for d in days[:28])
        late = mean(counts[d] for d in days[-28:])
        expected = (1 + spec["yearly_growth"]) ** ((len(days) - 28) / 365)
        assert abs(late / early - expected) < 0.12, spec["name"]
