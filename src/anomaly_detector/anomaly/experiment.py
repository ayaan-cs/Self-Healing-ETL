"""Phase 3 experiment: tune thresholds on some seeds, evaluate on others, write a report.

Scores are cached as <out>/scores-<seed>-<variant>.parquet so reruns only re-evaluate.
"""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..generator.warehouse import load_labels
from .detect import Thresholds, score_store
from .evaluate import (
    Label,
    fit_calibration,
    plot_reliability,
    positives,
    reliability,
    report,
    tune,
    windowed_labels,
)
from .stl import StlConfig

# False alerts per week allowed across the whole 50-table warehouse, per detector.
BUDGET = {"rows": 0.5, "nulls": 1.0, "quantiles": 2.5, "iforest": 1.0}
GRID = np.round(np.arange(3.0, 15.01, 0.5), 2)


def _scores(out: Path, name: str, store: Path, variant: str) -> pd.DataFrame:
    path = out / f"scores-{name}-{variant}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    if variant.startswith("prophet"):
        from .prophet_compare import score_store_prophet

        scores = score_store_prophet(store, pooled_holidays=variant == "prophet_pooled")
    else:
        scores = score_store(store, StlConfig(holiday_handling=variant == "holidays"))
    scores.to_parquet(path, index=False)
    return scores


def _pool(named: list[tuple[str, pd.DataFrame, list[Label]]]):
    """Concatenate seeds, prefixing table names so they stay distinct."""
    scores = pd.concat(
        [s.assign(table=name + "/" + s["table"], seed=name) for name, s, _ in named],
        ignore_index=True,
    )
    labels = [
        Label(name + "/" + a.anomaly_id, name + "/" + a.table, a.type, a.start, a.end, a.column)
        for name, _, labs in named
        for a in labs
    ]
    return scores, labels


def run(
    tune_sets: list[tuple[str, Path, Path]],
    eval_sets: list[tuple[str, Path, Path]],
    out: Path,
    prophet: bool = True,
) -> dict:
    """Each set: (name, warehouse dir, snapshot store dir)."""
    out.mkdir(parents=True, exist_ok=True)
    labels = {n: windowed_labels(load_labels(w)) for n, w, _ in tune_sets + eval_sets}

    tuning = [(n, _scores(out, n, s, "holidays"), labels[n]) for n, _, s in tune_sets]
    th, sweep = tune([s for _, s, _ in tuning], [lab for _, _, lab in tuning], BUDGET, GRID)
    sweep.to_csv(out / "threshold_sweep.csv", index=False)
    result: dict = {"budget_false_per_week": BUDGET, "thresholds": asdict(th)}
    result["tuning"] = report(*_pool(tuning), th)

    evals = {
        v: [(n, _scores(out, n, s, v), labels[n]) for n, _, s in eval_sets]
        for v in ("holidays", "no_holidays")
    }
    result["eval"] = {
        v: {"pooled": report(*_pool(sets), th), **{n: report(s, lab, th) for n, s, lab in sets}}
        for v, sets in evals.items()
    }

    train = pd.concat([positives(s, lab) for _, s, lab in tuning])
    test = pd.concat([positives(s, lab) for _, s, lab in evals["holidays"]])
    rel = reliability(fit_calibration(train), test)
    result["calibration"] = rel
    plot_reliability(
        rel,
        out / "reliability.png",
        "P(anomaly | |z|): logistic fit on tuning seeds, evaluated on held-out seeds "
        "(10 uniform bins; n = series-days per bin)",
    )

    if prophet:
        row_kinds = ("row_drop", "row_spike")
        rows_only = {n: [a for a in labels[n] if a.type in row_kinds] for n in labels}
        stl_rows = [(n, s[s["family"] == "rows"], rows_only[n]) for n, s, _ in evals["holidays"]]
        rows_th = Thresholds(th.rows, np.inf, np.inf, np.inf)
        result["prophet"] = {"stl_same_series": report(*_pool(stl_rows), rows_th)}
        only_rows = {
            "rows": BUDGET["rows"],
            "nulls": np.inf,
            "quantiles": np.inf,
            "iforest": np.inf,
        }
        for variant in ("prophet", "prophet_pooled"):
            p_tune = [(n, _scores(out, n, s, variant), rows_only[n]) for n, _, s in tune_sets]
            p_th, p_sweep = tune(
                [s for _, s, _ in p_tune], [lab for _, _, lab in p_tune], only_rows, GRID
            )
            p_sweep[p_sweep["family"] == "rows"].to_csv(out / f"{variant}_sweep.csv", index=False)
            p_eval = [(n, _scores(out, n, s, variant), rows_only[n]) for n, _, s in eval_sets]
            p_rows = Thresholds(p_th.rows, np.inf, np.inf, np.inf)
            result["prophet"][variant] = {
                "rows_threshold": p_th.rows,
                "budget_met": bool(
                    (p_sweep[p_sweep["family"] == "rows"]["false_per_week"] <= BUDGET["rows"]).any()
                ),
                "eval": report(*_pool(p_eval), p_rows),
                "eval_at_stl_threshold": report(*_pool(p_eval), rows_th),
            }

    (out / "phase3_report.json").write_text(json.dumps(result, indent=2, default=str))
    return result
