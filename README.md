# Self-Healing-ETL

Pipeline anomaly and schema drift detector. Phase 1 contains only the synthetic warehouse
generator used to train and evaluate later detectors.

## Setup

```bash
uv sync
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## Generate a warehouse

```bash
# Small default (5 tables, 120 days) for quick checks
uv run anomaly-detector generate --out data/warehouse

# Full scale: 50 tables, one year
uv run anomaly-detector generate --out data/full --tables 50 --days 365 \
    --min-rows 200 --max-rows 2000

uv run anomaly-detector summary --out data/full
```

Output is seeded (`--seed`, default 42) and deterministic.

```
<out>/warehouse.duckdb          one table per source, plus meta.schema_history and archive.*
<out>/labels/anomalies.parquet  ground-truth anomaly labels (also anomalies.json)
<out>/labels/holidays.parquet   holiday dates in range (also holidays.json)
<out>/labels/manifest.json      config and table specs
```

Everything under `labels/` is ground truth for evaluation; detectors should read only
`warehouse.duckdb`. Schema changes are placed independently, so a table can get several on the
same day, including a removal and an addition of the same type. Column types are limited to BIGINT, DOUBLE, VARCHAR, BOOLEAN, DATE and
TIMESTAMP so the tables load into Postgres unchanged.

## What is generated

- **Volumes:** `base_rows x (1 + yearly_growth)^(t/365) x weekly[weekday] x holiday_multiplier`
  with lognormal noise. "Business" tables dip on weekends and holidays; "consumer" tables rise.
- **Columns:** every table has `id`, `event_date`, `created_at` plus 5-10 columns of kinds
  amount (lognormal), count (Poisson), score (normal), category (weighted choice) and flag
  (Bernoulli). Most columns are never null; the rest have null rates between 0.1% and 15%.
- **Anomalies** start after a 28-day warmup, and windowed ones never overlap holidays or
  each other within a table. Each column gets at most one anomaly.

| type | label magnitude | window |
|---|---|---|
| `row_drop`, `row_spike` | multiplier on expected rows (0.05-0.5, 2-5) | 1-3 days |
| `null_spike` | null rate inside the window (0.4-0.9) | 1-5 days |
| `distribution_shift` | multiplier on values, or on the Poisson rate for counts (0.3-0.6 or 1.5-3) | 3-14 days |
| `column_added/removed/retyped/renamed` | none | start to last day |

Labels carry `table, column, type, start_date, end_date, magnitude, old_name, new_name,
old_type, new_type`. For renames `column` is the new name.

## Schema changes and the warehouse state

`warehouse.duckdb` holds each table as it looks after the last day, like a real warehouse
after migrations: added columns are NULL before they appeared, removed columns are gone,
retyped columns are cast for all rows, and renamed columns keep all their data under the new
name. `meta.schema_history` records each column version with `valid_from`/`valid_to`, so the
schema as of any day can be reconstructed. `archive.<table>` keeps each removed column's values
from before its removal, keyed by `id` (a pre-drop backup), so a replay can show removed columns
with real data. Detectors should read only the `main` schema.
