"""Optional comparison: Prophet on the row-count series only (needs the `prophet` extra).

Same protocol as the STL scorer: causal, refit every 7 days on all history so far (log1p rows),
weekly seasonality, yearly seasonality left to Prophet's default (off with under two years).
Holidays: `add_country_holidays` (one effect per holiday name, so each needs a past occurrence),
or `pooled_holidays=True`, one shared "holiday" effect like the STL scorer's. History days with
|z| > clean_z are set to NaN before the next fit (Prophet skips missing y), and after
`rebaseline_after` consecutive such days their values are restored, as in the STL scorer;
without that, 5 of 50 tables on seed 42 never re-anchored after a drift.
z = (y - yhat) / sigma, sigma = (yhat_upper - yhat_lower) / (2 * 1.2816) from the default 80%
interval. For parity with the STL scorer, scoring starts on
day 14, alerts are suppressed for the next 14 days, and each table's first holiday is suppressed.
"""

import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from ..snapshots.store import SnapshotStore
from .detect import holiday_calendar
from .series import table_series

Z80 = 1.2816
FORKSERVER = multiprocessing.get_context("forkserver")


def score_rows_prophet(
    series: pd.Series,
    holidays: set,
    min_history: int = 14,
    refit_every: int = 7,
    clean_z: float = 4.0,
    country: str = "US",
    pooled_holidays: bool = False,
    rebaseline_after: int = 14,
) -> pd.DataFrame:
    from prophet import Prophet

    logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
    full = series.asfreq("D")
    hist = pd.DataFrame({"ds": full.index, "y": full.to_numpy(dtype=float)})
    clean = hist.copy()
    pooled = pd.DataFrame({"holiday": "holiday", "ds": pd.to_datetime(sorted(holidays))})
    run: list[int] = []
    out = []
    for t in range(min_history, len(hist), refit_every):
        if pooled_holidays:
            model = Prophet(weekly_seasonality=True, daily_seasonality=False, holidays=pooled)
        else:
            model = Prophet(weekly_seasonality=True, daily_seasonality=False)
            model.add_country_holidays(country_name=country)
        model.fit(clean.iloc[:t])
        block = hist.iloc[t : t + refit_every]
        fc = model.predict(block[["ds"]])
        sigma = (fc["yhat_upper"] - fc["yhat_lower"]).to_numpy() / (2 * Z80)
        z = (block["y"].to_numpy() - fc["yhat"].to_numpy()) / sigma
        for i, day, y, yhat, s, zi in zip(
            block.index, block["ds"], block["y"], fc["yhat"], sigma, z, strict=True
        ):
            if np.isnan(y):
                continue
            if abs(zi) > clean_z:
                clean.loc[i, "y"] = np.nan
                run.append(i)
                if len(run) >= rebaseline_after:
                    clean.loc[run, "y"] = hist.loc[run, "y"]
                    run = []
            else:
                run = []
            out.append((day.date(), y, yhat, s, zi, day.date() in holidays))
    return pd.DataFrame(out, columns=["day", "value", "expected", "scale", "z", "holiday"])


def _table(table: str, root: Path, country: str, pooled: bool) -> pd.DataFrame:
    snap = SnapshotStore(root).read(table)
    cal = holiday_calendar(country, snap["partition_date"].min(), snap["partition_date"].max())
    rows = table_series(snap)[("rows", "")]
    scored = score_rows_prophet(rows, cal, country=country, pooled_holidays=pooled)
    return scored.assign(table=table, metric="rows", column="", family="rows")


def score_store_prophet(
    root: Path, country: str = "US", pooled_holidays: bool = False, workers: int | None = None
):
    tables = SnapshotStore(root).tables()
    with ProcessPoolExecutor(workers or os.cpu_count(), mp_context=FORKSERVER) as pool:
        frames = list(
            pool.map(
                partial(_table, root=Path(root), country=country, pooled=pooled_holidays), tables
            )
        )
    scores = pd.concat(frames, ignore_index=True)
    first = scores.groupby("table")["day"].transform("min")
    warm = (pd.to_datetime(scores["day"]) - pd.to_datetime(first)).dt.days < 14
    first_holiday = scores[scores["holiday"]].groupby("table")["day"].transform("min")
    scores["suppressed"] = warm | (scores["day"] == first_holiday.reindex(scores.index))
    scores["if_score"] = np.nan
    return scores
