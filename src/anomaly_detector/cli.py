import argparse
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from .anomaly.thresholds import Thresholds
from .generator.config import GeneratorConfig
from .generator.warehouse import generate, load_labels, summarize

WEBHOOK_HELP = "Slack (needs SLACK_WEBHOOK_URL); default is a dry run to --outbox"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="anomaly-detector")
    sub = parser.add_subparsers(dest="command", required=True)

    defaults = GeneratorConfig()
    gen = sub.add_parser("generate", help="write a synthetic warehouse with labeled anomalies")
    gen.add_argument("--out", type=Path, default=Path("data/warehouse"))
    gen.add_argument("--tables", type=int, default=defaults.n_tables)
    gen.add_argument("--days", type=int, default=defaults.n_days)
    gen.add_argument("--start", type=date.fromisoformat, default=defaults.start_date)
    gen.add_argument("--seed", type=int, default=defaults.seed)
    gen.add_argument("--country", default=defaults.country)
    gen.add_argument("--anomalies-per-table", type=float, default=defaults.anomalies_per_table)
    gen.add_argument("--min-rows", type=int, default=defaults.min_base_rows)
    gen.add_argument("--max-rows", type=int, default=defaults.max_base_rows)

    summ = sub.add_parser("summary", help="print row counts, date range and anomaly counts")
    summ.add_argument("--out", type=Path, default=Path("data/warehouse"))

    snap = sub.add_parser("snapshot", help="snapshot every table for one day and record drift")
    snap.add_argument("--store", type=Path, default=Path("data/snapshots"))
    src = snap.add_mutually_exclusive_group(required=True)
    src.add_argument("--duckdb", type=Path, help="path to a DuckDB database file")
    src.add_argument("--postgres", help="libpq connection string")
    snap.add_argument("--schema", help="schema to snapshot (default: main / public)")
    snap.add_argument(
        "--date", type=date.fromisoformat, help="partition day (default: yesterday, UTC)"
    )
    snap.add_argument("--run-id", help="default: run-<UTC timestamp>")

    appr = sub.add_parser("approve", help="approve a reviewed schema of a table as its baseline")
    appr.add_argument("--store", type=Path, default=Path("data/snapshots"))
    appr.add_argument("--table", required=True)
    appr.add_argument("--schema-id", required=True, help="as printed by snapshot / proposals")
    appr.add_argument("--by", required=True, help="name of the person approving")

    props = sub.add_parser("proposals", help="list open drift proposals")
    props.add_argument("--store", type=Path, default=Path("data/snapshots"))

    rep = sub.add_parser("replay", help="replay daily snapshots of a generated warehouse")
    rep.add_argument("--warehouse", type=Path, default=Path("data/warehouse"))
    rep.add_argument("--store", type=Path, default=Path("data/replay"))

    det = sub.add_parser("detect", help="score metric series and record anomaly alerts")
    det.add_argument("--store", type=Path, default=Path("data/snapshots"))
    det.add_argument("--run-id", help="default: detect-<UTC timestamp>")
    det.add_argument("--country", default="US", help="holiday calendar")
    det.add_argument("--no-holidays", action="store_true", help="disable holiday handling")
    th = Thresholds()
    for name in ("rows", "nulls", "quantiles"):
        det.add_argument(f"--{name}", type=float, default=getattr(th, name), help="|z| threshold")
    det.add_argument("--iforest", type=float, default=th.iforest, help="IF score threshold")

    exp = sub.add_parser("anomaly-eval", help="tune and evaluate the anomaly detectors")
    exp.add_argument("--tune", nargs="+", type=int, required=True, help="seeds under --data")
    exp.add_argument("--eval", nargs="+", type=int, required=True, help="seeds under --data")
    exp.add_argument("--data", type=Path, default=Path("data"), help="holds s<seed>, s<seed>-snap")
    exp.add_argument("--out", type=Path, default=Path("data/phase3"))
    exp.add_argument("--no-prophet", action="store_true")

    def queue_args(p):
        p.add_argument("--db", type=Path, default=Path("data/approvals.db"))
        p.add_argument("--expire-days", type=float, default=7.0, help="pending proposals expire")

    qin = sub.add_parser("queue-ingest", help="record open proposals and alerts for approval")
    queue_args(qin)
    qin.add_argument("--store", type=Path, default=Path("data/snapshots"))
    qin.add_argument("--allow-replay", action="store_true", help="ingest a replay store (demo)")

    qls = sub.add_parser("queue-list", help="list proposals in the approval queue")
    queue_args(qls)
    qls.add_argument("--state", help="pending, approved, rejected, expired or superseded")
    qls.add_argument("--limit", type=int, default=100)

    qtok = sub.add_parser("queue-token", help="issue a single-use approve or reject token")
    queue_args(qtok)
    qtok.add_argument("--proposal", required=True)
    qtok.add_argument("--action", choices=["approve", "reject"], required=True)
    qtok.add_argument("--to", required=True, help="the person who will decide")
    qtok.add_argument("--ttl-hours", type=float, default=24.0)

    srv = sub.add_parser("serve", help="serve the approval API (records decisions only)")
    queue_args(srv)
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=8000)
    srv.add_argument(
        "--allow-remote", action="store_true", help="required to bind a non-loopback address"
    )

    def detect_flow_args(p):
        p.add_argument("--store", default="data/snapshots")
        p.add_argument("--db", default="data/approvals.db")
        p.add_argument("--registry", default="data/registry.db")
        p.add_argument("--reviewer", help="issue signed review links to this person")
        p.add_argument("--base-url", default="http://127.0.0.1:8000", help="approval API URL")
        p.add_argument("--send", action="store_true", help=f"post to {WEBHOOK_HELP}")
        p.add_argument("--outbox", default="data/slack-outbox.jsonl", help="dry-run output")

    fdet = sub.add_parser("flow-detect", help="run the detect-and-propose flow once, then exit")
    detect_flow_args(fdet)
    src = fdet.add_mutually_exclusive_group()
    src.add_argument("--duckdb", help="snapshot this DuckDB file first")
    src.add_argument("--postgres", help="snapshot this Postgres database first")
    fdet.add_argument("--allow-replay", action="store_true")

    fapp = sub.add_parser("flow-apply", help="run the actions of approved decisions, once each")
    fapp.add_argument("--db", default="data/approvals.db")
    fapp.add_argument("--store", default="data/snapshots")
    fapp.add_argument("--registry", default="data/registry.db")

    fcmp = sub.add_parser("flow-compare", help="compare a threshold set with the champion")
    fcmp.add_argument("--db", default="data/approvals.db")
    fcmp.add_argument("--registry", default="data/registry.db")
    fcmp.add_argument("--data", default="data", help="holds <seed> and <seed>-snap")
    fcmp.add_argument("--seeds", nargs="+", required=True, help="e.g. s42 s7")
    fcmp.add_argument("--scores-dir", help="cached scores-<seed>-holidays.parquet")
    fcmp.add_argument("--by", required=True, help="who proposes the candidate")
    fcmp.add_argument("--budget", type=float, default=5.0, help="false alerts per week")
    for name in ("rows", "nulls", "quantiles", "iforest"):
        fcmp.add_argument(f"--{name}", type=float, default=getattr(th, name))

    fsrv = sub.add_parser("flows-serve", help="serve the detect and apply flows with Prefect")
    detect_flow_args(fsrv)
    fsrv.add_argument("--detect-cron", default="0 7 * * *", help="UTC cron for detection")
    fsrv.add_argument(
        "--apply-every-minutes", type=float, help="schedule the apply flow (default: manual)"
    )

    args = parser.parse_args(argv)
    if args.command.startswith("flow"):
        return _flows(args)
    if args.command.startswith("queue-") or args.command == "serve":
        return _approvals(args)
    if args.command == "detect":
        return _detect(args)
    if args.command == "anomaly-eval":
        from .anomaly.experiment import run

        def sets(seeds):
            return [(f"s{n}", args.data / f"s{n}", args.data / f"s{n}-snap") for n in seeds]

        result = run(sets(args.tune), sets(args.eval), args.out, prophet=not args.no_prophet)
        print(json.dumps(result["thresholds"]))
        print(json.dumps(result["eval"]["holidays"]["pooled"]["overall"]))
        return print(f"Report written to {args.out / 'phase3_report.json'}")
    if args.command == "snapshot":
        return _snapshot(args)
    if args.command == "approve":
        from .snapshots.daily import approve_schema
        from .snapshots.store import SnapshotStore

        store = SnapshotStore(args.store)
        resolved = approve_schema(store, args.table, args.schema_id, args.by)
        print(f"Approved schema {args.schema_id} of {args.table} (by {args.by})")
        return print(", ".join(f"{k}: {len(v)} proposals" for k, v in resolved.items()))
    if args.command == "proposals":
        from .snapshots.store import SnapshotStore

        for p in SnapshotStore(args.store).open_proposals():
            print(
                f"{p['detected_on']} {p['table']}: {p['certainty']} {p['kind']} {p['column']} "
                f"(schema {p['schema_id']}) {p['evidence']}".rstrip()
            )
        return None
    if args.command == "replay":
        return _replay(args)
    if args.command == "generate":
        cfg = GeneratorConfig(
            n_tables=args.tables,
            n_days=args.days,
            start_date=args.start,
            seed=args.seed,
            country=args.country,
            anomalies_per_table=args.anomalies_per_table,
            min_base_rows=args.min_rows,
            max_base_rows=args.max_rows,
        )
        labels = generate(cfg, args.out)
        print(f"Wrote {cfg.n_tables} tables, {len(labels)} anomalies to {args.out}")
    print(summarize(args.out))


def _snapshot(args) -> None:
    from .snapshots.daily import run_daily
    from .snapshots.sources import DuckDBSource, PostgresSource
    from .snapshots.store import SnapshotStore

    now = datetime.now(UTC)
    day = args.date or now.date() - timedelta(days=1)
    run_id = args.run_id or now.strftime("run-%Y%m%dT%H%M%SZ")
    store = SnapshotStore(args.store)
    if args.duckdb:
        import duckdb

        with duckdb.connect(str(args.duckdb), read_only=True) as con:
            results = run_daily(DuckDBSource(con, args.schema or "main"), store, day, run_id)
    else:
        import psycopg

        with psycopg.connect(args.postgres, autocommit=True) as conn:
            source = PostgresSource(conn, args.schema or "public")
            results = run_daily(source, store, day, run_id)
    for table, (sid, events) in results.items():
        if events is None:
            print(f"{table}: no approved schema yet; review it, then approve schema {sid}")
        for e in events or []:
            print(f"{table}: {e.certainty} {e.kind} {e.column} (schema {sid}) {e.evidence}")
    print(f"Snapshot {run_id} of {len(results)} tables written to {args.store}")


def _detect(args) -> None:
    from .anomaly.detect import alerts_from, record_alerts, score_store
    from .anomaly.stl import StlConfig
    from .snapshots.store import SnapshotStore

    run_id = args.run_id or datetime.now(UTC).strftime("detect-%Y%m%dT%H%M%SZ")
    cfg = StlConfig(holiday_handling=not args.no_holidays)
    th = Thresholds(args.rows, args.nulls, args.quantiles, args.iforest)
    alerts = alerts_from(score_store(args.store, cfg, args.country), th)
    path = record_alerts(SnapshotStore(args.store), alerts, run_id)
    for (detector, family), n in alerts.groupby(["detector", "family"]).size().items():
        print(f"{detector} {family}: {n} alerts")
    print(f"{len(alerts)} proposed alerts recorded to {path} (nothing acted on)")


def _flows(args) -> None:
    import os

    # Prefect's server sends anonymous usage data on startup unless this is off.
    os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")
    from .orchestration import flows

    notify = {
        "reviewer": args.reviewer,
        "base_url": args.base_url,
        "send": args.send,
        "outbox": args.outbox,
    } if hasattr(args, "reviewer") else {}  # fmt: skip
    if args.command == "flow-detect":
        result = flows.detect_flow(
            store=args.store, db=args.db, registry=args.registry, duckdb=args.duckdb,
            postgres=args.postgres, allow_replay=args.allow_replay, **notify,
        )  # fmt: skip
    elif args.command == "flow-apply":
        result = flows.apply_flow(db=args.db, store=args.store, registry=args.registry)
    elif args.command == "flow-compare":
        result = flows.compare_flow(
            db=args.db, registry=args.registry, data=args.data, seeds=args.seeds,
            candidate={k: getattr(args, k) for k in ("rows", "nulls", "quantiles", "iforest")},
            proposer=args.by, scores_dir=args.scores_dir, budget_false_per_week=args.budget,
        )  # fmt: skip
    else:
        every = args.apply_every_minutes
        return flows.serve_flows(
            {"store": args.store, "db": args.db, "registry": args.registry, **notify},
            {"db": args.db, "store": args.store, "registry": args.registry},
            args.detect_cron,
            timedelta(minutes=every) if every else None,
        )
    print(json.dumps(result, indent=2, default=str))


def _approvals(args) -> None:
    import ipaddress

    from .approvals import tokens
    from .approvals.queue import ApprovalQueue

    queue = ApprovalQueue(args.db, timedelta(days=args.expire_days))
    if args.command == "queue-ingest":
        from .approvals.ingest import ingest

        new = ingest(queue, args.store, allow_replay=args.allow_replay)
        return print(
            f"Recorded {len(new['drift'])} drift and {len(new['anomaly'])} anomaly proposals"
        )
    if args.command == "queue-list":
        for p in queue.list_proposals(args.state, args.limit):
            print(f"{p['proposal_id']} {p['state']:<10} {p['expires_at'][:16]} {p['summary']}")
        return None
    if args.command == "queue-token":
        proposal = queue.get(args.proposal)
        if proposal is None or proposal["state"] != "pending":
            state = "unknown" if proposal is None else proposal["state"]
            raise SystemExit(f"proposal {args.proposal} is {state}, not pending")
        secret = tokens.load_secret()
        ttl = timedelta(hours=args.ttl_hours)
        return print(
            tokens.issue(secret, args.proposal, args.action, args.to, datetime.now(UTC), ttl)
        )
    host = args.host
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if not loopback and not args.allow_remote:
        raise SystemExit(f"refusing to bind {host}; pass --allow-remote to expose the API")
    import uvicorn

    from .approvals.api import create_app

    uvicorn.run(create_app(queue, tokens.load_secret()), host=host, port=args.port)


def _replay(args) -> None:
    from .snapshots.replay import evaluate, replay
    from .snapshots.store import SnapshotStore

    cfg = json.loads((args.warehouse / "labels" / "manifest.json").read_text())["config"]
    start = date.fromisoformat(cfg["start_date"])
    end = start + timedelta(days=cfg["n_days"] - 1)
    found = replay(args.warehouse, SnapshotStore(args.store), start, end)
    report = evaluate(found, load_labels(args.warehouse))
    (args.store / "eval.json").write_text(json.dumps(report, indent=2))
    print(f"{'kind':<10} {'labels':>6} {'found':>6} {'tp':>4} {'precision':>9} {'recall':>7}")
    for kind, m in [*report["per_kind"].items(), ("overall", report["overall"])]:
        p, r = (f"{v:.3f}" if v is not None else "-" for v in (m["precision"], m["recall"]))
        print(
            f"{kind:<10} {m['labels']:>6} {m['detected']:>6} {m['true_positives']:>4} {p:>9} {r:>7}"
        )
    print(f"Missed: {len(report['missed'])}, false positives: {len(report['false_positives'])}")


if __name__ == "__main__":
    main()
