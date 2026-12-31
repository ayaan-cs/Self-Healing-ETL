"""Score every metric series in a snapshot store and record alerts. Detect and record only.

Alerts are written once per run to <store>/anomaly/alerts-<run_id>.parquet with status
"proposed"; an existing file is never overwritten. Nothing acts on an alert.
"""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date
from functools import partial
from pathlib import Path

import holidays as holidays_lib
import numpy as np
import pandas as pd

from ..snapshots.store import RUN_ID, SnapshotStore
from .iforest import score_table, table_features
from .series import FAMILY, table_series
from .stl import StlConfig, score_series
from .thresholds import Thresholds

# fork() from a process with threads (BLAS, pyarrow) can deadlock.
FORKSERVER = multiprocessing.get_context("forkserver")


def holiday_calendar(country: str, first: date, last: date) -> set[date]:
    cal = holidays_lib.country_holidays(country, years=range(first.year, last.year + 1))
    return {d for d in cal if first <= d <= last}


def _score_table(table: str, root: Path, cfg: StlConfig, country: str) -> pd.DataFrame:
    snap = SnapshotStore(root).read(table)
    days = snap["partition_date"]
    cal = holiday_calendar(country, days.min(), days.max())
    frames = []
    series_by_key = table_series(snap)
    counts = np.expm1(series_by_key[("rows", "")])
    for (metric, column), series in series_by_key.items():
        scored = score_series(series, metric, cal, cfg, None if metric == "rows" else counts)
        if len(scored):
            frames.append(scored.assign(table=table, metric=metric, column=column))
    scores = pd.concat(frames, ignore_index=True)
    scores["family"] = scores["metric"].map(FAMILY)
    if_scores = score_table(table_features(scores))
    scores = scores.merge(
        if_scores.rename_axis("day").reset_index().assign(table=table),
        on=["table", "day"],
        how="left",
    )
    return scores


def score_store(
    root: Path, cfg: StlConfig | None = None, country: str = "US", workers: int | None = None
) -> pd.DataFrame:
    """STL scores for every series (one row per series-day) with the table's IF score."""
    tables = SnapshotStore(root).tables()
    work = partial(_score_table, root=Path(root), cfg=cfg or StlConfig(), country=country)
    with ProcessPoolExecutor(workers or os.cpu_count(), mp_context=FORKSERVER) as pool:
        frames = list(pool.map(work, tables))
    return pd.concat(frames, ignore_index=True)


def alerts_from(scores: pd.DataFrame, th: Thresholds) -> pd.DataFrame:
    """STL alerts (one per series-day) and IsolationForest alerts (one per table-day)."""
    limit = scores["family"].map({"rows": th.rows, "nulls": th.nulls, "quantiles": th.quantiles})
    stl = scores[(scores["z"].abs() >= limit) & ~scores["suppressed"]]
    stl = stl.assign(detector="stl", score=stl["z"], threshold=limit[stl.index])
    tables = scores.drop_duplicates(["table", "day"])
    forest = tables[(tables["if_score"] >= th.iforest) & ~tables["holiday"]]
    forest = forest.assign(
        detector="iforest",
        score=forest["if_score"],
        threshold=th.iforest,
        metric="",
        column="",
        family="multivariate",
    )
    cols = ["detector", "table", "day", "family", "metric", "column", "score", "threshold"]
    return pd.concat([stl[cols], forest[cols]], ignore_index=True).assign(status="proposed")


def record_alerts(store: SnapshotStore, alerts: pd.DataFrame, run_id: str) -> Path:
    if not RUN_ID.match(run_id):
        raise ValueError(f"run_id {run_id!r} must match {RUN_ID.pattern}")
    path = store.root / "anomaly" / f"alerts-{run_id}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        alerts.to_parquet(f, index=False)
    return path


def without_holidays(cfg: StlConfig) -> StlConfig:
    return replace(cfg, holiday_handling=False)
