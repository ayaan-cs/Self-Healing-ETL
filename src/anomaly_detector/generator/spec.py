"""Random but deterministic table and column definitions."""

from dataclasses import dataclass, field

import numpy as np

DOMAINS = ["sales", "web", "billing", "inventory", "support", "marketing", "logistics", "finance"]
ENTITIES = ["orders", "events", "invoices", "payments", "shipments", "tickets", "sessions"]

# Column kind -> (SQL type, candidate names). SQL types are portable to Postgres.
KINDS: dict[str, tuple[str, list[str]]] = {
    "amount": ("DOUBLE", ["amount", "price", "revenue", "discount", "fee", "tax", "cost"]),
    "count": ("BIGINT", ["quantity", "items", "clicks", "visits", "retries", "units"]),
    "score": ("DOUBLE", ["score", "rating", "temperature", "latency_ms", "weight"]),
    "category": ("VARCHAR", ["status", "channel", "region", "segment", "tier", "device"]),
    "flag": ("BOOLEAN", ["is_test", "is_returning", "is_promo", "is_flagged", "is_mobile"]),
}
CATEGORY_VOCAB = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
# Most columns are never null; the rest have small, realistic null rates.
NULL_RATES = [0.0, 0.0, 0.0, 0.001, 0.01, 0.03, 0.08, 0.15]


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    kind: str
    null_rate: float
    params: dict = field(default_factory=dict)

    @property
    def sql_type(self) -> str:
        return KINDS[self.kind][0]

    @property
    def numeric(self) -> bool:
        return self.kind in ("amount", "count", "score")


@dataclass(frozen=True)
class TableSpec:
    name: str
    base_rows: float
    yearly_growth: float
    # Multipliers for Monday..Sunday.
    weekly: tuple[float, ...]
    holiday_multiplier: float
    noise_sigma: float
    columns: tuple[ColumnSpec, ...]

    @property
    def pattern(self) -> str:
        return "business" if self.weekly[5] < 1 else "consumer"


def make_column(kind: str, name: str, rng: np.random.Generator) -> ColumnSpec:
    if kind == "amount":
        params = {"log_mean": float(np.log(rng.uniform(10, 200))), "log_sd": rng.uniform(0.3, 0.9)}
    elif kind == "count":
        params = {"lam": rng.uniform(1, 20)}
    elif kind == "score":
        params = {"mean": rng.uniform(10, 100), "sd": rng.uniform(2, 15)}
    elif kind == "category":
        n = int(rng.integers(3, len(CATEGORY_VOCAB) + 1))
        params = {"values": CATEGORY_VOCAB[:n], "probs": rng.dirichlet(np.ones(n) * 2).tolist()}
    else:
        params = {"p": rng.uniform(0.05, 0.5)}
    null_rate = float(rng.choice(NULL_RATES))
    return ColumnSpec(name=name, kind=kind, null_rate=null_rate, params=params)


def make_columns(rng: np.random.Generator) -> tuple[ColumnSpec, ...]:
    n_cols = int(rng.integers(5, 11))
    kinds = list(KINDS)
    # One of every kind first, so each table has numeric, categorical and boolean columns.
    chosen = kinds + [str(k) for k in rng.choice(kinds, size=n_cols - len(kinds))]
    used: set[str] = set()
    cols = []
    for kind in chosen:
        name = unique_name(str(rng.choice(KINDS[kind][1])), used)
        used.add(name)
        cols.append(make_column(kind, name, rng))
    return tuple(cols)


def unique_name(base: str, used: set[str]) -> str:
    name, i = base, 2
    while name in used:
        name, i = f"{base}_{i}", i + 1
    return name


def make_table_specs(n_tables: int, min_rows: int, max_rows: int, rng: np.random.Generator):
    names = [f"{d}_{e}" for d in DOMAINS for e in ENTITIES]
    picked = sorted(rng.choice(names, size=n_tables, replace=False).tolist())
    specs = []
    for name in picked:
        if rng.random() < 0.6:
            weekend = rng.uniform(0.35, 0.6)
            holiday = rng.uniform(0.25, 0.55)
        else:
            weekend = rng.uniform(1.2, 1.5)
            holiday = rng.uniform(1.3, 1.8)
        weekday = rng.uniform(0.95, 1.05, size=5)
        weekly = (*(float(w) for w in weekday), float(weekend), float(weekend * 0.9))
        specs.append(
            TableSpec(
                name=name,
                base_rows=float(np.exp(rng.uniform(np.log(min_rows), np.log(max_rows)))),
                yearly_growth=float(rng.uniform(-0.1, 0.6)),
                weekly=weekly,
                holiday_multiplier=float(holiday),
                noise_sigma=float(rng.uniform(0.03, 0.08)),
                columns=make_columns(rng),
            )
        )
    return specs
