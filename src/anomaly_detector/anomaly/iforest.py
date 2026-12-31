"""IsolationForest over each table's daily vector of STL z-scores (multivariate shifts).

Features per table-day don't depend on which columns exist, so schema changes don't break them:
z of row count, the largest |z| among null rates, medians and IQRs, the mean |z| over all column
metrics, and the share of column metrics with |z| > 2. A forest per table is refit every
`refit_every` days on the trailing `window` non-holiday days and scores the following days.
Score = -score_samples, so higher is more anomalous.
"""

import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURES = ["z_rows", "max_null", "max_p50", "max_iqr", "mean_abs", "share_gt2"]


def table_features(scores: pd.DataFrame) -> pd.DataFrame:
    """`scores`: one table's STL scores with columns metric, day, z, holiday."""
    absz = scores.assign(absz=scores["z"].abs())
    cols = absz[absz["metric"] != "rows"]
    by_day = cols.groupby("day")
    feats = pd.DataFrame(
        {
            "z_rows": absz[absz["metric"] == "rows"].set_index("day")["z"],
            "max_null": cols[cols["metric"] == "null_pct"].groupby("day")["absz"].max(),
            "max_p50": cols[cols["metric"] == "p50"].groupby("day")["absz"].max(),
            "max_iqr": cols[cols["metric"] == "iqr"].groupby("day")["absz"].max(),
            "mean_abs": by_day["absz"].mean(),
            "share_gt2": by_day["absz"].apply(lambda a: float((a > 2).mean())),
        }
    ).fillna(0.0)
    feats["holiday"] = absz.groupby("day")["holiday"].any().reindex(feats.index, fill_value=False)
    return feats.sort_index()


def score_table(
    feats: pd.DataFrame, window: int = 84, min_train: int = 28, refit_every: int = 7, seed: int = 0
) -> pd.Series:
    days = list(feats.index)
    out = {}
    for t in range(min_train, len(days), refit_every):
        train = feats.iloc[max(0, t - window) : t]
        train = train[~train["holiday"]][FEATURES]
        if len(train) < min_train:
            continue
        forest = IsolationForest(random_state=seed).fit(train.to_numpy())
        block = feats.iloc[t : t + refit_every]
        scores = -forest.score_samples(block[FEATURES].to_numpy())
        out.update(zip(block.index, scores.tolist(), strict=True))
    return pd.Series(out, name="if_score", dtype=float)
