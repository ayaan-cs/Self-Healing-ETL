"""Build one table's rows: daily volumes, column values, then schema changes."""

from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .anomalies import AnomalyLabel
from .spec import ColumnSpec, TableSpec

ARROW_TYPES = {
    "BIGINT": pa.int64(),
    "DOUBLE": pa.float64(),
    "VARCHAR": pa.string(),
    "BOOLEAN": pa.bool_(),
    "DATE": pa.date32(),
    "TIMESTAMP": pa.timestamp("us"),
}
FIXED_COLUMNS = (("id", "BIGINT"), ("event_date", "DATE"), ("created_at", "TIMESTAMP"))


def expected_volumes(spec: TableSpec, days: list[date], holidays: set[date]) -> np.ndarray:
    """Clean expected row count per day: trend x weekly seasonality x holiday effect."""
    t = np.arange(len(days))
    trend = spec.base_rows * (1 + spec.yearly_growth) ** (t / 365)
    weekly = np.array([spec.weekly[d.weekday()] for d in days])
    holiday = np.array([spec.holiday_multiplier if d in holidays else 1.0 for d in days])
    return trend * weekly * holiday


def daily_counts(
    spec: TableSpec,
    days: list[date],
    holidays: set[date],
    labels: list[AnomalyLabel],
    rng: np.random.Generator,
) -> np.ndarray:
    expected = expected_volumes(spec, days, holidays)
    noise = rng.lognormal(0.0, spec.noise_sigma, size=len(days))
    multiplier = np.ones(len(days))
    for a in labels:
        if a.type in ("row_drop", "row_spike"):
            multiplier[[a.covers(d) for d in days]] = a.magnitude
    return np.maximum(np.round(expected * noise * multiplier), 0).astype(np.int64)


def build_raw_table(
    spec: TableSpec,
    days: list[date],
    counts: np.ndarray,
    labels: list[AnomalyLabel],
    rng: np.random.Generator,
) -> pa.Table:
    """All rows with every column ever present (pre-schema-change names and types)."""
    n = int(counts.sum())
    event_day = np.repeat(np.array(days, dtype="datetime64[D]"), counts)
    seconds = rng.integers(0, 86_400, size=n).astype("timedelta64[s]")
    data = {
        "id": pa.array(np.arange(1, n + 1, dtype=np.int64)),
        "event_date": pa.array(event_day),
        "created_at": pa.array((event_day + seconds).astype("datetime64[us]")),
    }
    added = [a.added_column for a in labels if a.type == "column_added"]
    for col in (*spec.columns, *added):
        data[col.name] = _column_values(col, event_day, labels, rng)
    return pa.table(data)


def _column_values(col: ColumnSpec, event_day, labels, rng) -> pa.Array:
    n = len(event_day)
    p = col.params
    if col.kind == "amount":
        values = np.round(rng.lognormal(p["log_mean"], p["log_sd"], size=n), 2)
    elif col.kind == "count":
        values = rng.poisson(p["lam"], size=n).astype(np.int64)
    elif col.kind == "score":
        values = np.round(rng.normal(p["mean"], p["sd"], size=n), 3)
    elif col.kind == "category":
        values = rng.choice(np.array(p["values"]), size=n, p=p["probs"])
    else:
        values = rng.random(n) < p["p"]

    null_rate = np.full(n, col.null_rate)
    for a in labels:
        if a.column != col.name or a.type not in ("null_spike", "distribution_shift"):
            continue
        in_window = _in_window(event_day, a)
        if a.type == "null_spike":
            null_rate[in_window] = a.magnitude
        elif col.kind == "count":
            # Scaling the Poisson rate, not the drawn values, avoids rounding small counts to 0.
            values[in_window] = rng.poisson(p["lam"] * a.magnitude, size=int(in_window.sum()))
        else:
            values[in_window] = values[in_window] * a.magnitude
    mask = rng.random(n) < null_rate
    return pa.array(values, mask=mask, type=ARROW_TYPES[col.sql_type])


def _in_window(event_day: np.ndarray, a: AnomalyLabel) -> np.ndarray:
    return (event_day >= np.datetime64(a.start_date)) & (event_day <= np.datetime64(a.end_date))


def apply_schema_changes(raw: pa.Table, labels: list[AnomalyLabel]) -> pa.Table:
    """The table as it looks after the last day: the warehouse's current state.

    Added columns are NULL before they appeared, removed columns are dropped, retyped
    columns are cast for all rows, and renamed columns keep their data under the new name.
    """
    table = raw
    event_day = raw.column("event_date").to_numpy()
    for a in labels:
        if a.type == "column_added":
            col = table.column(a.column)
            before = pa.array(event_day < np.datetime64(a.start_date))
            nulls = pa.nulls(len(col), type=col.type)
            idx = table.schema.get_field_index(a.column)
            table = table.set_column(idx, a.column, pc.if_else(before, nulls, col))
        elif a.type == "column_removed":
            table = table.drop_columns([a.column])
        elif a.type == "column_retyped":
            idx = table.schema.get_field_index(a.column)
            cast = table.column(a.column).cast(ARROW_TYPES[a.new_type])
            table = table.set_column(idx, a.column, cast)
        elif a.type == "column_renamed":
            names = [a.new_name if n == a.old_name else n for n in table.column_names]
            table = table.rename_columns(names)
    return table


def removed_columns(raw: pa.Table, labels: list[AnomalyLabel]) -> pa.Table | None:
    """`id` plus each removed column's values from before its removal (NULL from then on).

    This is the pre-drop backup that lets a replay show removed columns with their real data.
    """
    removed = [a for a in labels if a.type == "column_removed"]
    if not removed:
        return None
    event_day = raw.column("event_date").to_numpy()
    table = raw.select(["id"])
    for a in removed:
        col = raw.column(a.column)
        before = pa.array(event_day < np.datetime64(a.start_date))
        table = table.append_column(a.column, pc.if_else(before, col, pa.nulls(len(col), col.type)))
    return table


def schema_history(
    spec: TableSpec, labels: list[AnomalyLabel], first: date, last: date
) -> list[dict]:
    """SCD2-style column versions, one row per (column name, type) validity interval.

    `ordinal_position` is the column's stable slot in the raw layout, so a renamed column
    keeps the slot of its old name. `valid_to` is None while the version is current.
    """
    added = [a.added_column for a in labels if a.type == "column_added"]
    slots = [*FIXED_COLUMNS, *((c.name, c.sql_type) for c in (*spec.columns, *added))]
    changes = {
        a.old_name or a.column: a
        for a in labels
        if a.type in ("column_removed", "column_retyped", "column_renamed")
    }
    starts = {a.column: a.start_date for a in labels if a.type == "column_added"}
    rows = []
    for pos, (name, sql_type) in enumerate(slots, start=1):

        def version(col, typ, frm, to, _pos=pos):
            return {
                "table_name": spec.name,
                "column_name": col,
                "data_type": typ,
                "ordinal_position": _pos,
                "valid_from": frm,
                "valid_to": to,
            }

        a = changes.get(name)
        valid_from = starts.get(name, first)
        if a is None:
            rows.append(version(name, sql_type, valid_from, None))
            continue
        day_before = date.fromordinal(a.start_date.toordinal() - 1)
        rows.append(version(name, sql_type, valid_from, day_before))
        if a.type == "column_retyped":
            rows.append(version(name, a.new_type, a.start_date, None))
        elif a.type == "column_renamed":
            rows.append(version(a.new_name, sql_type, a.start_date, None))
    return rows
