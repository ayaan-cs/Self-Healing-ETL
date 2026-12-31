from dataclasses import dataclass


@dataclass(frozen=True)
class Thresholds:
    """|z| at or above which a series raises an alert, per metric family, and the IF score.

    Defaults: the smallest values within a budget of false alerts per week across a 50-table
    warehouse (rows 0.5, nulls 1, quantiles 2.5, IF 1) on synthetic seeds 1001 and 1002.
    """

    rows: float = 4.0
    nulls: float = 4.5
    quantiles: float = 4.5
    iforest: float = 0.67
