import argparse
from datetime import date
from pathlib import Path

from .generator.config import GeneratorConfig
from .generator.warehouse import generate, summarize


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

    args = parser.parse_args(argv)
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


if __name__ == "__main__":
    main()
