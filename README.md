# Self-Healing-ETL

Pipeline anomaly and schema drift detector. Phase 1 is the synthetic warehouse generator used
to train and evaluate detectors; Phase 2 adds metadata snapshots and schema drift detection;
Phase 3 adds metric anomaly detection on the snapshots; Phase 4 adds a human approval queue
that records decisions on those proposals (and runs nothing); Phase 5 adds Prefect flows that
propose, Slack alerts with signed review links, and a model registry, with actions run only from
logged human approvals; Phase 6 packages the system with Docker Compose and adds a static
evaluation report.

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

## Snapshots and schema drift (Phase 2)

A daily snapshot records, per table, day and column: row count, null count and %, distinct
count, p05/p25/p50/p75/p95 (numeric columns) and the column's type, nullability and ordinal.
Sources: DuckDB, Postgres (psycopg 3) and an optional Snowflake adapter
(`uv sync --extra snowflake`). They share one SQL query; see `snapshots/sources.py`.

```bash
# Snapshot every table for one day (default: yesterday, UTC) and record drift proposals
uv run anomaly-detector snapshot --duckdb data/full/warehouse.duckdb --date 2025-12-31
uv run anomaly-detector snapshot --postgres "postgresql://user@localhost/db" --schema public
uv run anomaly-detector proposals                       # open proposals, with their schema ids
uv run anomaly-detector approve --table orders --schema-id 3f2a9c1d0b7e --by alice

# Replay a generated year day by day and score drift detection against the labels
uv run anomaly-detector replay --warehouse data/full --store data/replay
```

```
<store>/snapshots/table=<t>/date=<d>/part-<run_id>.parquet  append-only snapshot rows
<store>/approvals.jsonl   approved schemas with their schema ids (latest per table is current)
<store>/proposals.jsonl   drift proposals and their resolutions (approved / superseded)
<store>/REPLAY            marks a replay store; live runs and approve refuse it
<store>/eval.json         replay only: precision, recall, misses and false positives
```

Every row carries `snapshot_at` and every frame is validated by the Pandera schema in
`snapshots/format.py`. Appends are all-or-nothing and never overwrite: files are staged under a
temporary name and linked into place, and a repeated run id raises `FileExistsError`.

Drift is diffed against the last *approved* schema and only recorded, each change once while
its proposal is open. Nothing is approved automatically: `approve` names the schema id the
reviewer looked at, so drift that arrived later is not approved with it. Proposals reflected in
the approved schema become `approved`, the rest `superseded` (the next run proposes them again
if they persist). Renames are inferred from the same type plus similar stats (null rate,
uniqueness, quartiles within half an IQR), or the same ordinal position on Postgres, whose
ordinals are never reused; DuckDB renumbers ordinals after `DROP COLUMN`, so ordinals are not
used there. Renames are always reported as `possible`.

The replay keeps simulated approvals in its own store (`REPLAY` marker) and reads removed
columns from `archive.*`, so a same-day removal and addition of the same type can show up as a
false rename, as it would in a live warehouse.

`snapshot`, `proposals` and `approve` default to `--store data/snapshots`. Postgres tests run
when `POSTGRES_TEST_DSN` points at a database they may create a `snapshot_test` schema in, and
are skipped otherwise.

## Metric anomaly detection (Phase 3)

Every snapshot metric becomes a daily series: log row count per table, and per column the null
rate plus, for numeric columns, the median and IQR. Each series gets a causal forecast and a
robust z-score (`anomaly/stl.py`):

- Every 7 days, STL (period 7, robust) is fit on the last 56 days of *cleaned* history; with
  two or more years of history MSTL adds a 365-day component. Days are forecast as the last
  trend value plus the same weekday's seasonal value.
- The scale is the MAD of the series' own past out-of-sample forecast errors, floored. Column
  metrics are scaled by sampling noise (errors x sqrt(rows)), and integer-like quantiles by
  their step size. z = (value - forecast) / scale; the first 14 scored days are suppressed.
- Days with |z| > 4, holidays and missing days are replaced by their forecast in the history
  used for later fits; after 14 consecutive such days the new level is accepted.
- Holidays come from the `holidays` calendar (`--country`, default US). Each series learns its
  own holiday offset from past holidays; its first holiday is suppressed.

An alert fires when |z| reaches the family threshold (`--rows`, `--nulls`, `--quantiles`).
IsolationForest (`anomaly/iforest.py`) scores each table-day's vector of z-scores (row z, the
largest null / median / IQR |z|, mean |z| and the share above 2), refit weekly on the trailing
84 non-holiday days, and alerts at `--iforest`.

```bash
# Score a snapshot store and record proposed alerts (nothing is acted on). Default thresholds
# (rows 4.0, nulls 4.5, quantiles 4.5, IF 0.67) were tuned on synthetic seeds 1001 and 1002
uv run anomaly-detector detect --store data/replay

# Tune thresholds on some generated seeds and evaluate on others (needs data/s<seed> and
# data/s<seed>-snap from generate + replay); Prophet comparison needs `uv sync --extra prophet`,
# the reliability plot `--extra report`
uv run anomaly-detector anomaly-eval --tune 1001 1002 --eval 42 7 123 2942 --out data/phase3
```

```
<store>/anomaly/alerts-<run_id>.parquet  proposed alerts; a repeated run id raises FileExistsError
<out>/phase3_report.json                 per-type precision/recall, false alerts/week, time to detect
<out>/threshold_sweep.csv                recall and false alerts/week per threshold (tuning seeds)
<out>/reliability.png                    calibration of P(anomaly | |z|) on the evaluation seeds
```

## Approval queue (Phase 4)

Drift proposals (Phase 2) and anomaly alerts (Phase 3) are recorded in a SQLite queue in WAL
mode (`approvals/queue.py`). Each proposal is *pending* until it gets exactly one decision:
*approved* or *rejected* by a person, *expired* after 7 days (`--expire-days`), or *superseded*
when a newer proposal arrives for the same table column (drift) or detector series (anomaly).
Both tables are insert-only (triggers abort UPDATE and DELETE), so the decision log records who
decided, when and why, and can't be edited. Expiry and supersession are logged as `system`.

Deciding needs a signed, single-use token (HMAC-SHA256, `approvals/tokens.py`) for one proposal
and one action, issued to a named person. The secret comes from `APPROVAL_TOKEN_SECRET` (32 or
more bytes) and is never stored. Decisions are **only recorded**: no endpoint retrains,
promotes, rolls back, suppresses or changes a schema. Approved actions will run as separate
flows (Phase 5).

```bash
export APPROVAL_TOKEN_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
uv run anomaly-detector queue-ingest --store data/snapshots     # record open proposals + alerts
uv run anomaly-detector queue-list --state pending
uv run anomaly-detector queue-token --proposal <id> --action approve --to alice
uv run anomaly-detector serve                                  # http://127.0.0.1:8000/docs
curl -X POST localhost:8000/proposals/<id>/approve \
     -H 'content-type: application/json' -d '{"token": "<token>", "reason": "expected change"}'
```

`serve` binds 127.0.0.1 by default and refuses any other address unless you pass `--allow-remote`.
Read endpoints: `GET /health`, `/proposals?state=`, `/proposals/{id}`, `/decisions`. Decision
endpoints: `POST /proposals/{id}/approve` and `/reject` with `{"token", "reason"}`. A bad,
tampered or expired token returns 401, a reused token or a proposal that isn't pending returns
409, and an unknown proposal returns 404.

## Flows, Slack alerts and the model registry (Phase 5)

Prefect OSS flows (`orchestration/flows.py`) keep detection and action apart:

- **`detect-and-propose`** can snapshot a source first (`--duckdb` / `--postgres`). It then scores
  the store with the champion thresholds, records alerts, puts the new proposals in the queue,
  sends a Slack digest and exits. It never waits for or acts on a decision.
- **`compare-and-propose-promotion`** scores a candidate threshold set against the champion on
  labeled synthetic warehouses and registers the candidate with its metrics. If the candidate
  loses no recall, stays within the false-alert budget and is strictly better on one of the two,
  the flow proposes promoting it. It never moves an alias.
- **`apply-approved-actions`** runs the action of each decision a person approved with a signed
  token, once each. It logs claimed, succeeded or failed in the queue's insert-only
  `action_runs` table, and it doesn't retry a failed action. The actions:
  - Accepting a schema change approves that schema as the table's baseline (Phase 2).
  - Confirming an anomaly appends it to `<store>/anomaly/confirmed.jsonl`.
  - Promoting a model points the registry alias at the proposed version.

  Decisions made by `system` (expired or superseded) and decisions without a token never run.

Slack alerts (`orchestration/notify.py`) are a **dry run by default**: payloads go to `--outbox`
as JSON lines and nothing is sent. `--send` posts to the incoming webhook in
`SLACK_WEBHOOK_URL`, at most 1 message per second, and waits for `Retry-After` on a 429. Each
message lists up to 10 proposals. With `--reviewer`, each proposal gets Approve and Reject links
signed for that person. A link opens the API's `/review/<id>` page, which keeps the token in the
URL fragment, so the token never reaches a server log. Opening a link records nothing: the
reviewer enters a reason and confirms.

A proposal counts as notified only after its message was delivered (dry run or sent). If a send
fails, the proposals stay recorded and the next detect run notifies them. `--send` with a missing
or non-https `SLACK_WEBHOOK_URL` stops before anything is recorded.

The model registry (`orchestration/registry.py`) is SQLite: insert-only `model_versions` and
`alias_log` tables. An alias such as `champion` can only move through the apply flow, from a
person's token-signed approval of a `promote_model` proposal naming that exact version. The
detect flow uses the champion's thresholds, or the defaults while no champion is set.

```bash
export APPROVAL_TOKEN_SECRET=...   # as in Phase 4
uv run anomaly-detector flow-detect --store data/snapshots --reviewer alice     # dry-run Slack
uv run anomaly-detector flow-compare --seeds s42 s7 --scores-dir data/phase3 --by alice \
    --rows 4.5 --nulls 5.0 --quantiles 5.0 --iforest 0.7
uv run anomaly-detector serve          # reviewers approve or reject from the links
uv run anomaly-detector flow-apply     # runs approved actions once each
uv run anomaly-detector flows-serve --reviewer alice   # daily detect at 07:00 UTC; apply is manual
```

The flow commands set `PREFECT_SERVER_ANALYTICS_ENABLED=false` unless you set it yourself.

## Docker Compose (Phase 6)

Three containers, built from `docker/`:

| service | image | what it runs |
|---|---|---|
| `prefect` | `docker/prefect.Dockerfile` (Prefect 3.10.0) | the Prefect OSS API and UI on http://127.0.0.1:4200 |
| `approval` | `docker/app.Dockerfile` | the approval API on http://127.0.0.1:8000: queue, signed tokens, review pages |
| `detector` | `docker/app.Dockerfile` | `flows-serve`: registers the flows with Prefect and serves the daily detect schedule |

The approval app and the detector share the `app-data` volume, which holds the snapshot store, the
SQLite queue and registry, and the Slack dry-run outbox. Ports are published on 127.0.0.1 only.
The approval API binds `0.0.0.0` inside its container (`--allow-remote`), because a published port
cannot reach a loopback bind inside a container. Nothing in the stack approves or applies
anything: a person decides through the approval app, and `flow-apply` runs only when started by
hand.

```bash
# APPROVAL_TOKEN_SECRET: at least 32 random bytes, e.g. python3 -c "import secrets; print(secrets.token_urlsafe(48))"
echo "APPROVAL_TOKEN_SECRET=<your secret>" > .env    # git-ignored; Compose reads it
docker compose up -d --build --wait

# Put a snapshot store with an approved baseline at /data/live (see scripts/demo.sh), then:
docker compose exec detector prefect deployment run detect-and-propose/detect --watch
docker compose exec detector anomaly-detector queue-list --db /data/approvals.db --state pending
docker compose exec detector cat /data/slack-outbox.jsonl        # dry-run Slack messages with review links
# After a person approves or rejects in the browser:
docker compose exec detector anomaly-detector flow-apply \
    --db /data/approvals.db --store /data/live --registry /data/registry.db

docker compose down        # add -v to delete the volumes
```

To send real Slack alerts, add `SLACK_WEBHOOK_URL` to the detector's environment and `--send` to
its command in `compose.yaml`.

### Demo

```bash
bash scripts/demo.sh
```

The script writes a demo secret to `.env` if there is none, builds and starts the stack, generates
a synthetic warehouse, snapshots it day by day, adds a column to one source table, and runs the
detect deployment once. It then lists the pending proposals and stops. Nothing is approved or
applied. `DAYS=60 bash scripts/demo.sh` uses a longer history.

## Evaluation report

`docs/evaluation-report.md` is a static report of the Phase 3 held-out metrics: thresholds,
recall by anomaly type, alerts by detector family, the Prophet comparison and calibration. It is
rendered from the `phase3_report.json` that `anomaly-eval` writes; the renderer copies numbers
and computes none:

```bash
uv run anomaly-detector anomaly-eval --tune 1001 1002 --eval 42 7 123 2942 --data data --out data/phase3
python3 scripts/evaluation_report.py data/phase3/phase3_report.json docs/evaluation-report.md
```
