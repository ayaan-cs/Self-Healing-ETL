"""Match alerts to the generator's windowed anomaly labels and compute the report metrics.

Matching (an alert's day must fall inside the label window, start..end inclusive):
  rows family, z < 0      -> row_drop on the same table
  rows family, z > 0      -> row_spike on the same table
  nulls family            -> null_spike on the same table and column
  quantiles family        -> distribution_shift on the same table and column
  iforest (table-day)     -> any windowed label on the same table
An alert that matches nothing is a false alert, except an "echo": an alert on the same series
(for IF: the same table) within `ECHO_DAYS` after a label window ends, which is the series
returning to normal. Echoes are counted separately, neither true nor false.
Time to detect = first matching alert day - label start day (0 = detected on the first day).
"""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from .detect import Thresholds, alerts_from

WINDOWED = ("row_drop", "row_spike", "null_spike", "distribution_shift")
FAMILY_OF = {
    "row_drop": "rows",
    "row_spike": "rows",
    "null_spike": "nulls",
    "distribution_shift": "quantiles",
}
ECHO_DAYS = 7


@dataclass(frozen=True)
class Label:
    anomaly_id: str
    table: str
    type: str
    start: date
    end: date
    column: str


def windowed_labels(labels: list[dict]) -> list[Label]:
    return [
        Label(
            a["anomaly_id"],
            a["table"],
            a["type"],
            date.fromisoformat(a["start_date"]),
            date.fromisoformat(a["end_date"]),
            a["column"] or "",
        )
        for a in labels
        if a["type"] in WINDOWED
    ]


def _label_rows(labels: list[Label]) -> pd.DataFrame:
    """One row per (label, day in window, plus echo days flagged)."""
    rows = []
    for a in labels:
        for d in range((a.end - a.start).days + 1 + ECHO_DAYS):
            day = a.start + timedelta(d)
            rows.append((a.anomaly_id, a.table, a.type, a.column, day, day > a.end))
    return pd.DataFrame(rows, columns=["anomaly_id", "table", "type", "column", "day", "echo"])


def _stl_kind(alerts: pd.DataFrame) -> pd.Series:
    kind = alerts["family"].map({"nulls": "null_spike", "quantiles": "distribution_shift"})
    rows = alerts["family"] == "rows"
    return kind.mask(rows, np.where(alerts["score"] < 0, "row_drop", "row_spike"))


def match(alerts: pd.DataFrame, labels: list[Label]) -> pd.DataFrame:
    """`alerts` with columns outcome (tp / echo / fp) and anomaly_id (for tp)."""
    lab = _label_rows(labels)
    alerts = alerts.reset_index(drop=True).assign(_i=lambda d: d.index)
    stl = alerts[alerts["detector"] == "stl"].assign(type=lambda d: _stl_kind(d))
    stl = stl.assign(column=stl["column"].where(stl["family"] != "rows", ""))
    lab_stl = lab.assign(column=lab["column"].where(~lab["type"].str.startswith("row"), ""))
    m_stl = stl.merge(lab_stl, on=["table", "day", "type", "column"])
    forest = alerts[alerts["detector"] == "iforest"]
    m_if = forest.merge(lab.drop(columns=["column", "type"]), on=["table", "day"])
    hits = pd.concat([m_stl, m_if])[["_i", "anomaly_id", "echo"]]
    hits = hits.sort_values("echo").drop_duplicates("_i")  # in-window beats echo
    out = alerts.merge(hits, on="_i", how="left")
    out["outcome"] = np.where(
        out["anomaly_id"].isna(), "fp", np.where(out["echo"].eq(True), "echo", "tp")
    )
    out.loc[out["outcome"] != "tp", "anomaly_id"] = None
    return out.drop(columns=["_i", "echo"])


def scored_weeks(scores: pd.DataFrame) -> float:
    """Warehouse-weeks during which alerts could fire (days with any unsuppressed score).

    Pooled seeds (a `seed` column) are separate warehouses, so their weeks add up.
    """
    live = scores[~scores["suppressed"]]
    if "seed" in live:
        return live.groupby("seed")["day"].nunique().sum() / 7
    return live["day"].nunique() / 7


def report(scores: pd.DataFrame, labels: list[Label], th: Thresholds) -> dict:
    alerts = match(alerts_from(scores, th), labels)
    weeks = scored_weeks(scores)
    tp = alerts[alerts["outcome"] == "tp"]
    out: dict = {"weeks": round(weeks, 1), "per_type": {}, "per_detector": {}}
    for kind in WINDOWED:
        ids = {a.anomaly_id: a for a in labels if a.type == kind}
        first = {}
        by_detector = {}
        for det in ("stl", "iforest"):
            hit = tp[(tp["detector"] == det) & tp["anomaly_id"].isin(ids)]
            by_detector[det] = hit["anomaly_id"].nunique()
            for aid, day in hit.groupby("anomaly_id")["day"].min().items():
                first[aid] = min(first.get(aid, day), day)
        ttd = [(first[a] - ids[a].start).days for a in first]
        stl_k = alerts[(alerts["detector"] == "stl") & (_stl_kind(alerts) == kind)]
        n_stl = int((stl_k["outcome"] != "echo").sum())
        out["per_type"][kind] = {
            "labels": len(ids),
            "recall_stl": _ratio(by_detector["stl"], len(ids)),
            "recall_iforest": _ratio(by_detector["iforest"], len(ids)),
            "recall_any": _ratio(len(first), len(ids)),
            "stl_alerts": n_stl,
            "stl_precision": _ratio(int((stl_k["outcome"] == "tp").sum()), n_stl),
            "ttd_days_median": float(np.median(ttd)) if ttd else None,
            "ttd_days_mean": round(float(np.mean(ttd)), 2) if ttd else None,
            "ttd_days_max": int(max(ttd)) if ttd else None,
            "missed": sorted(set(ids) - set(first)),
        }
    for det, fam in [("stl", "rows"), ("stl", "nulls"), ("stl", "quantiles"), ("iforest", None)]:
        a = alerts[alerts["detector"] == det]
        if fam:
            a = a[a["family"] == fam]
        n = int((a["outcome"] != "echo").sum())
        fp = int((a["outcome"] == "fp").sum())
        out["per_detector"][fam or det] = {
            "alerts": n,
            "echo": int((a["outcome"] == "echo").sum()),
            "false": fp,
            "precision": _ratio(n - fp, n),
            "false_per_week": round(fp / weeks, 2),
        }
    fp_all = int((alerts["outcome"] == "fp").sum())
    n_all = int((alerts["outcome"] != "echo").sum())
    out["overall"] = {
        "alerts": n_all,
        "false": fp_all,
        "precision": _ratio(n_all - fp_all, n_all),
        "false_per_week": round(fp_all / weeks, 2),
        "recall_any": _ratio(
            sum(
                out["per_type"][k]["labels"] * (out["per_type"][k]["recall_any"] or 0)
                for k in WINDOWED
            ),
            len(labels),
        ),
    }
    holiday_days = set(scores.loc[scores["holiday"], "day"])
    out["overall"]["false_on_holidays"] = int(
        ((alerts["outcome"] == "fp") & alerts["day"].isin(holiday_days)).sum()
    )
    return out


def _ratio(a: float, b: float) -> float | None:
    return round(a / b, 3) if b else None


def tune(
    scores_list: list[pd.DataFrame],
    labels_list: list[list[Label]],
    budget: dict[str, float],
    grid: np.ndarray,
) -> tuple[Thresholds, pd.DataFrame]:
    """Smallest threshold per family whose false alerts/week (mean over seeds) is within budget.

    Returns the chosen thresholds and the whole sweep (threshold, family, recall, false/week).
    """
    sweep = []
    for value in grid:
        th = Thresholds(value, value, value, iforest=float(value))
        for fam in ("rows", "nulls", "quantiles"):
            sweep.append(_sweep_point(scores_list, labels_list, th, fam, float(value)))
    for value in np.round(np.arange(0.50, 0.80, 0.01), 2):
        th = Thresholds(np.inf, np.inf, np.inf, iforest=float(value))
        sweep.append(_sweep_point(scores_list, labels_list, th, "iforest", float(value)))
    sweep = pd.DataFrame(sweep)
    chosen = {}
    for fam, limit in budget.items():
        ok = sweep[(sweep["family"] == fam) & (sweep["false_per_week"] <= limit)]
        chosen[fam] = float(ok["threshold"].min()) if len(ok) else float(sweep["threshold"].max())
    return Thresholds(
        chosen["rows"], chosen["nulls"], chosen["quantiles"], chosen["iforest"]
    ), sweep


def _sweep_point(scores_list, labels_list, th, fam, value) -> dict:
    fp = weeks = found = total = 0
    kinds = [k for k, f in FAMILY_OF.items() if f == fam] if fam != "iforest" else list(WINDOWED)
    for scores, labels in zip(scores_list, labels_list, strict=True):
        alerts = match(alerts_from(scores, th), labels)
        det = "iforest" if fam == "iforest" else "stl"
        a = alerts[alerts["detector"] == det]
        if fam != "iforest":
            a = a[a["family"] == fam]
        fp += int((a["outcome"] == "fp").sum())
        weeks += scored_weeks(scores)
        ids = {x.anomaly_id for x in labels if x.type in kinds}
        found += len(ids & set(a.loc[a["outcome"] == "tp", "anomaly_id"]))
        total += len(ids)
    return {
        "family": fam,
        "threshold": value,
        "recall": _ratio(found, total),
        "false_per_week": round(fp / weeks, 2),
    }


def positives(scores: pd.DataFrame, labels: list[Label]) -> pd.DataFrame:
    """Unsuppressed STL score rows with y = 1 inside a matching label window, 0 otherwise.

    Echo days (up to ECHO_DAYS after a window on the same series) are dropped.
    """
    s = scores[~scores["suppressed"]].copy()
    s["type"] = np.where(
        s["family"] == "rows",
        np.where(s["z"] < 0, "row_drop", "row_spike"),
        s["family"].map({"nulls": "null_spike", "quantiles": "distribution_shift"}),
    )
    s["key_col"] = s["column"].where(s["family"] != "rows", "")
    lab = _label_rows(labels)
    lab["key_col"] = lab["column"].where(~lab["type"].str.startswith("row"), "")
    lab["family"] = lab["type"].map(FAMILY_OF)
    lab = lab.drop_duplicates(["table", "day", "family", "key_col", "type"])
    # rows: a window day of either row type counts for the series; the sign decides the type.
    keyed = s.merge(
        lab[["table", "day", "family", "key_col", "type", "echo"]],
        on=["table", "day", "family", "key_col"],
        how="left",
        suffixes=("", "_lab"),
    )
    in_window = keyed["echo"].eq(False) & (keyed["type"] == keyed["type_lab"])
    echo_or_wrong_sign = keyed["type_lab"].notna() & ~in_window
    keyed = keyed[~echo_or_wrong_sign].assign(y=in_window[~echo_or_wrong_sign].astype(int))
    return keyed[["table", "day", "family", "metric", "column", "z", "y"]]


def fit_calibration(train: pd.DataFrame) -> dict[str, LogisticRegression]:
    """P(anomaly | |z|) per family: logistic regression on log1p(|z|)."""
    return {
        fam: LogisticRegression().fit(np.log1p(g[["z"]].abs().to_numpy()), g["y"].to_numpy())
        for fam, g in train.groupby("family")
    }


def reliability(models: dict, test: pd.DataFrame, n_bins: int = 10) -> dict:
    out = {}
    for fam, g in test.groupby("family"):
        p = models[fam].predict_proba(np.log1p(g[["z"]].abs().to_numpy()))[:, 1]
        y = g["y"].to_numpy()
        prob_true, prob_pred = calibration_curve(y, p, n_bins=n_bins, strategy="uniform")
        counts = np.histogram(p, bins=np.linspace(0, 1, n_bins + 1))[0]
        out[fam] = {
            "n": len(y),
            "positives": int(y.sum()),
            "brier": round(float(brier_score_loss(y, p)), 5),
            "brier_base_rate": round(float(brier_score_loss(y, np.full(len(y), y.mean()))), 5),
            "prob_pred": prob_pred.round(4).tolist(),
            "prob_true": prob_true.round(4).tolist(),
            "bin_counts": counts[counts > 0].tolist(),
        }
    return out


def plot_reliability(rel: dict, path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = list(rel)
    fig, axes = plt.subplots(1, len(fams), figsize=(4.2 * len(fams), 4.2))
    for ax, fam in zip(np.atleast_1d(axes), fams, strict=True):
        r = rel[fam]
        ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
        ax.plot(r["prob_pred"], r["prob_true"], "o-")
        for x, y, n in zip(r["prob_pred"], r["prob_true"], r["bin_counts"], strict=True):
            ax.annotate(f"n={n}", (x, y), fontsize=6, xytext=(3, -8), textcoords="offset points")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_title(f"{fam}: Brier {r['brier']:.4f} (base {r['brier_base_rate']:.4f})", fontsize=9)
        ax.set_xlabel("predicted P(anomaly)")
        ax.set_ylabel("observed frequency")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
