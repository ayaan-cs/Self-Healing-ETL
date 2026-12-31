import argparse
import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from .anomaly.thresholds import Thresholds
from .generator.config import GeneratorConfig
from .generator.warehouse import generate, load_labels, summarize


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

    args = parser.parse_args(argv)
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
