#!/usr/bin/env bash
# Short demo of the Compose stack on synthetic data. It detects and proposes only: it prints
# review links and stops. A person approves or rejects in the browser, and only then does
# `docker compose exec detector anomaly-detector flow-apply ...` run anything.
set -euo pipefail
cd "$(dirname "$0")/.."

# Compose reads .env for every command; the file stays local (.gitignore) and holds a demo secret.
if [ ! -f .env ] && [ -n "${APPROVAL_TOKEN_SECRET:-}" ]; then
  echo "Using APPROVAL_TOKEN_SECRET from the environment; export it again for later compose commands."
elif [ ! -f .env ]; then
  umask 077
  echo "APPROVAL_TOKEN_SECRET=$(python3 -c "import secrets; print(secrets.token_urlsafe(48))")" > .env
  echo "Wrote a demo APPROVAL_TOKEN_SECRET to .env (git-ignored)."
fi
if [ -f .env ]; then set -a; . ./.env; set +a; fi

DAYS=${DAYS:-45}
START=2025-01-01
detector() { docker compose exec -T detector anomaly-detector "$@" < /dev/null; }
day() { date -u -d "$START + $1 days" +%F; }

echo "== Building and starting Prefect, the approval app and the detector"
docker compose up -d --build --wait

echo "== Generating a synthetic warehouse ($DAYS days, seed 11) and snapshotting it day by day"
detector generate --out /data/wh --tables 3 --days "$DAYS" --seed 11 >/dev/null
detector snapshot --store /data/live --duckdb /data/wh/warehouse.duckdb --date "$START" --run-id day-0 >/dev/null
detector snapshot --store /data/live --duckdb /data/wh/warehouse.duckdb --date "$(day 1)" --run-id day-1 |
  sed -n "s/^\(.*\): no approved schema yet; review it, then approve schema \([0-9a-f]*\).*/\1 \2/p" |
  while read -r table schema; do
    detector approve --store /data/live --table "$table" --schema-id "$schema" --by demo-setup >/dev/null
  done
for i in $(seq 2 $((DAYS - 2))); do
  detector snapshot --store /data/live --duckdb /data/wh/warehouse.duckdb --date "$(day "$i")" --run-id "day-$i" >/dev/null
done

echo "== Changing the source schema: marketing_payments gains a column"
docker compose exec -T detector python -c \
  "import duckdb; c = duckdb.connect('/data/wh/warehouse.duckdb'); c.execute('ALTER TABLE marketing_payments ADD COLUMN coupon_code VARCHAR'); c.close()" < /dev/null
detector snapshot --store /data/live --duckdb /data/wh/warehouse.duckdb --date "$(day $((DAYS - 1)))" --run-id "day-$((DAYS - 1))"

echo "== Running the scheduled detect flow once, now"
docker compose exec -T detector prefect deployment run detect-and-propose/detect --watch < /dev/null

echo "== Proposals waiting for review"
detector queue-list --db /data/approvals.db --state pending

cat <<EOF

Nothing was approved or applied. To review:
  approval queue and API:  http://127.0.0.1:8000/proposals
  Prefect UI:              http://127.0.0.1:4200
  Slack dry-run messages:  docker compose exec detector cat /data/slack-outbox.jsonl
Open a review link from the outbox, enter a reason and confirm. Then run approved actions once:
  docker compose exec detector anomaly-detector flow-apply --db /data/approvals.db --store /data/live --registry /data/registry.db
Stop with: docker compose down        (add -v to delete the volumes)
EOF
