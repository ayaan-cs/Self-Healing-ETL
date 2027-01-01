"""Causal STL forecast + robust z-score for one daily metric series.

Every `refit_every` days the series is decomposed on the trailing `window` days of *cleaned*
history only (no future data), and each following day is forecast as the last trend value
plus the seasonal value of the same weekday a week earlier. With at least `yearly_min_history`
days of history, MSTL adds a 365-day seasonal component (MSTL drops periods longer than half
the series, so yearly seasonality needs two years of data).

Scale: the MAD (x 1.4826) of the series' own past out-of-sample forecast errors over the last
`window` scored days, updated daily and floored (see `scale_floor`); in-sample STL residuals
on a 56-day window were 5-10x too small. Until `min_errors` errors exist (holidays add none),
days use the in-sample scale and are suppressed (scored, never alerted).
z = (value - expected) / scale. Column metrics carry sampling noise ~ 1/sqrt(rows), so their
errors are stored times sqrt(rows that day) and the scale is divided by sqrt(rows on the scored
day); weekend days with few rows were otherwise 2-4x over-alerted.

Cleaning: history keeps days with |z| <= clean_z; other days, holidays and missing days are
replaced by their forecast, so an anomaly does not leak into the baseline that judges the days
after it. After `rebaseline_after` consecutive cleaned days the shift is accepted as the new
level and those days get their actual values back. Restoring a short shift instead lets robust
STL absorb it into the weekly component, which then mis-forecasts the same weekdays for weeks.

Holidays (from the public calendar) are handled by learning each series' own holiday offset:
the median residual of the holidays seen so far is added to the forecast of the next holiday.
A series' first holiday has nothing to learn from and is suppressed.
"""

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import MSTL, STL

MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True)
class StlConfig:
    window: int = 56
    min_history: int = 14
    refit_every: int = 7
    clean_z: float = 4.0
    min_errors: int = 14
    rebaseline_after: int = 14
    yearly_min_history: int = 730
    holiday_handling: bool = True


def scale_floor(metric: str, history: np.ndarray) -> float:
    """Smallest residual scale, from the raw (uncleaned) recent values.

    Flat series (a never-null column) would otherwise divide by ~0. Quantiles of integer-like
    columns flip between grid values (2 -> 1 -> 2) while most forecast errors are ~0, so their
    floor is half the typical non-zero day-to-day step: one step scores |z| ~ 2.
    """
    if metric == "rows":
        return 0.02  # 2% on log1p(rows)
    if metric == "null_pct":
        return 0.005  # half a percentage point
    x = history[~np.isnan(history)]
    steps = np.abs(np.diff(x))
    steps = steps[steps > 0]
    half_step = 0.5 * float(np.median(steps)) if len(steps) else 0.0
    if len(x) and np.all(x == np.round(x)):
        half_step = max(half_step, 0.5)  # integer-valued: moves by at least 1
    return max(0.01 * float(np.median(np.abs(x))) if len(x) else 0.0, half_step) + 1e-9


def _fill(history: np.ndarray) -> np.ndarray:
    """Fill gaps with the value a week earlier, then the previous value (STL needs no NaN)."""
    s = pd.Series(history)
    s = s.fillna(s.shift(7)).ffill().bfill()
    return s.to_numpy()


def _forecast(clean: np.ndarray, t: int, cfg: StlConfig):
    """Expected values for days t .. t+refit_every-1, and the in-sample residual scale."""
    if t >= cfg.yearly_min_history:
        history = _fill(clean[:t])
        fit = MSTL(history, periods=(7, 365)).fit()
        weekly, yearly = fit.seasonal[:, 0], fit.seasonal[:, 1]
        expected = [
            fit.trend[-1] + weekly[len(history) - 7 + h % 7] + yearly[t + h - 365]
            for h in range(cfg.refit_every)
        ]
        resid = fit.resid[-cfg.window :]
    else:
        history = _fill(clean[max(0, t - cfg.window) : t])
        # Robust STL's bisquare weights scale with the median |residual|; when most of the
        # window is one value that is ~0 and the fit breaks (trend 19.3 on 53 eights, 3 nines).
        robust = mad_sigma(history) > 0
        fit = STL(history, period=7, robust=robust).fit()
        expected = [
            fit.trend[-1] + fit.seasonal[len(history) - 7 + h % 7] for h in range(cfg.refit_every)
        ]
        resid = fit.resid
    return np.array(expected), mad_sigma(resid)


def mad_sigma(errors) -> float:
    errors = np.asarray(errors, dtype=float)
    return MAD_TO_SIGMA * float(np.median(np.abs(errors - np.median(errors))))


def score_series(
    series: pd.Series,
    metric: str,
    holidays: set[date],
    cfg: StlConfig = StlConfig(),
    counts: pd.Series | None = None,
) -> pd.DataFrame:
    """Score every day after `min_history`; `series` is indexed by day (Timestamp).

    `counts`: the table's row count per day, to scale column metrics by sampling noise.
    """
    if series.empty:
        return pd.DataFrame()
    full = series.asfreq("D")
    days = full.index.date
    y = full.to_numpy(dtype=float)
    if counts is None:
        root_n = np.ones(len(y))
    else:
        n = counts.reindex(full.index).to_numpy(dtype=float)
        root_n = np.sqrt(np.where(np.isnan(n) | (n < 1), np.nanmedian(n), n))
    clean = y.copy()
    holiday_residuals: list[float] = []
    errors: list[float] = []
    cleaned = np.zeros(len(y), dtype=bool)
    out = []
    for t in range(cfg.min_history, len(y), cfg.refit_every):
        if np.isnan(clean[max(0, t - cfg.window) : t]).mean() > 0.5:
            continue
        expected, in_sample = _forecast(clean, t, cfg)
        floor = scale_floor(metric, y[max(0, t - cfg.window) : t])
        for h in range(min(cfg.refit_every, len(y) - t)):
            i = t + h
            exp = expected[h]
            warm = len(errors) < cfg.min_errors
            unit = in_sample if warm else mad_sigma(errors[-cfg.window :]) / root_n[i]
            scale = max(unit, floor)
            holiday = days[i] in holidays
            suppressed = warm
            if holiday and cfg.holiday_handling:
                if holiday_residuals:
                    exp += float(np.median(holiday_residuals))
                else:
                    suppressed = True
            if np.isnan(y[i]):
                clean[i] = expected[h]
                continue
            z = (y[i] - exp) / scale
            if holiday:
                holiday_residuals.append(y[i] - expected[h])
            else:
                errors.append((y[i] - exp) * root_n[i])
            if holiday and cfg.holiday_handling:
                clean[i] = expected[h]
            elif not warm and abs(z) > cfg.clean_z:
                recent = range(max(0, i - cfg.rebaseline_after + 1), i)
                if len(recent) == cfg.rebaseline_after - 1 and cleaned[recent].all():
                    for j in recent:
                        if cleaned[j]:
                            clean[j], cleaned[j] = y[j], False
                else:
                    clean[i], cleaned[i] = expected[h], True
            out.append((days[i], y[i], exp, scale, z, holiday, suppressed))
    return pd.DataFrame(
        out, columns=["day", "value", "expected", "scale", "z", "holiday", "suppressed"]
    )
