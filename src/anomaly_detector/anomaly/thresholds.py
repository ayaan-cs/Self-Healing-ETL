from dataclasses import dataclass


@dataclass(frozen=True)
class Thresholds:
    """|z| at or above which a series raises an alert, per metric family, and the IF score."""

    rows: float = 4.0
    nulls: float = 4.0
    quantiles: float = 4.0
    iforest: float = 0.65
