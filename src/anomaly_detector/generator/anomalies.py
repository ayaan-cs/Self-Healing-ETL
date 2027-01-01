"""Plan injected anomalies and their ground-truth labels.

Magnitude meaning by type:
  row_drop, row_spike  - multiplier on the expected daily row count (drop < 1 < spike)
  null_spike           - null rate of the column inside the window
  distribution_shift   - multiplier applied to the column's values inside the window
                         (for count columns, to the Poisson rate)
  column_*             - none; schema changes persist from start_date to the last day
"""

from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta

import numpy as np

from .spec import KINDS, ColumnSpec, TableSpec, make_column, unique_name

VOLUME_TYPES = ("row_drop", "row_spike")
COLUMN_TYPES = ("null_spike", "distribution_shift")
SCHEMA_TYPES = ("column_added", "column_removed", "column_retyped", "column_renamed")
ANOMALY_TYPES = VOLUME_TYPES + COLUMN_TYPES + SCHEMA_TYPES

RETYPES = {"BIGINT": ["DOUBLE", "VARCHAR"], "DOUBLE": ["VARCHAR"], "BOOLEAN": ["VARCHAR"]}


@dataclass(frozen=True)
class AnomalyLabel:
    anomaly_id: str
    table: str
    type: str
    start_date: date
    end_date: date
    column: str | None = None
    magnitude: float | None = None
    old_name: str | None = None
    new_name: str | None = None
    old_type: str | None = None
    new_type: str | None = None
    # Spec of the new column for column_added; not part of the public label.
    added_column: ColumnSpec | None = None

    def to_record(self) -> dict:
        d = asdict(self)
        d.pop("added_column")
        d["start_date"] = self.start_date.isoformat()
        d["end_date"] = self.end_date.isoformat()
        return d

    def covers(self, day: date) -> bool:
        return self.start_date <= day <= self.end_date


def plan_anomalies(
    specs: list[TableSpec],
    days: list[date],
    holidays: set[date],
    per_table: float,
    warmup_days: int,
    rng: np.random.Generator,
) -> list[AnomalyLabel]:
    total = round(per_table * len(specs))
    # Cycle through every type so each appears once total >= len(ANOMALY_TYPES).
    types = [ANOMALY_TYPES[i % len(ANOMALY_TYPES)] for i in range(total)]
    rng.shuffle(types)
    taken_cols: dict[str, set[str]] = {s.name: set() for s in specs}
    windows: dict[str, list[tuple[date, date]]] = {s.name: [] for s in specs}
    labels: list[AnomalyLabel] = []
    for kind in types:
        for table_idx in rng.permutation(len(specs)):
            spec = specs[table_idx]
            label = _place(
                kind, spec, days, holidays, warmup_days, taken_cols[spec.name], windows, rng
            )
            if label is not None:
                labels.append(replace(label, anomaly_id=f"a{len(labels):04d}"))
                break
    return sorted(labels, key=lambda a: (a.table, a.start_date, a.anomaly_id))


def _place(kind, spec, days, holidays, warmup_days, taken, windows, rng):
    free = [c for c in spec.columns if c.name not in taken]
    if kind in SCHEMA_TYPES:
        start = days[int(rng.integers(warmup_days, len(days)))]
        return _schema_change(kind, spec, free, taken, start, days[-1], rng)

    lengths = {"row_drop": (1, 3), "row_spike": (1, 3), "null_spike": (1, 5)}
    lo, hi = lengths.get(kind, (3, 14))
    window = _free_window(days, holidays, warmup_days, lo, hi, windows[spec.name], rng)
    if window is None:
        return None
    start, end = window
    if kind in VOLUME_TYPES:
        mag = rng.uniform(0.05, 0.5) if kind == "row_drop" else rng.uniform(2.0, 5.0)
        windows[spec.name].append(window)
        return AnomalyLabel("", spec.name, kind, start, end, magnitude=round(float(mag), 3))
    if kind == "null_spike":
        candidates = [c for c in free if c.null_rate < 0.05]
        mag = rng.uniform(0.4, 0.9)
    else:
        candidates = [c for c in free if c.numeric]
        mag = rng.uniform(1.5, 3.0) if rng.random() < 0.5 else rng.uniform(0.3, 0.6)
    if not candidates:
        return None
    col = candidates[int(rng.integers(len(candidates)))]
    taken.add(col.name)
    windows[spec.name].append(window)
    return AnomalyLabel(
        "", spec.name, kind, start, end, column=col.name, magnitude=round(float(mag), 3)
    )


def _schema_change(kind, spec, free, taken, start, end, rng):
    base = AnomalyLabel("", spec.name, kind, start, end)
    if kind == "column_added":
        new_kind = str(rng.choice(list(KINDS)))
        all_names = {c.name for c in spec.columns} | taken
        name = unique_name(str(rng.choice(KINDS[new_kind][1])) + "_v2", all_names)
        taken.add(name)
        col = make_column(new_kind, name, rng)
        return replace(base, column=name, new_name=name, new_type=col.sql_type, added_column=col)
    candidates = free if kind != "column_retyped" else [c for c in free if c.sql_type in RETYPES]
    if not candidates:
        return None
    col = candidates[int(rng.integers(len(candidates)))]
    taken.add(col.name)
    if kind == "column_removed":
        return replace(base, column=col.name, old_name=col.name, old_type=col.sql_type)
    if kind == "column_retyped":
        new_type = str(rng.choice(RETYPES[col.sql_type]))
        return replace(base, column=col.name, old_type=col.sql_type, new_type=new_type)
    all_names = {c.name for c in spec.columns} | taken
    new_name = unique_name(f"{col.name}_renamed", all_names)
    taken.add(new_name)
    return replace(
        base, column=new_name, old_name=col.name, new_name=new_name, old_type=col.sql_type
    )


def _free_window(days, holidays, warmup_days, lo, hi, used, rng, tries=50):
    """A window of non-holiday days that does not overlap the table's other windows."""
    for _ in range(tries):
        length = int(rng.integers(lo, hi + 1))
        i = int(rng.integers(warmup_days, len(days) - length + 1))
        start, end = days[i], days[i + length - 1]
        if any(start + timedelta(d) in holidays for d in range(length)):
            continue
        if any(start <= u_end and u_start <= end for u_start, u_end in used):
            continue
        return start, end
    return None
