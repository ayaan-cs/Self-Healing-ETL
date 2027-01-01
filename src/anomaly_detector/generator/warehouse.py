"""Generate a synthetic warehouse directory and summarize an existing one.

Layout of `out_dir`:
  warehouse.duckdb          one table per synthetic source table, plus meta.schema_history and
                            archive.<table> (pre-removal values of removed columns, keyed by id)
  labels/anomalies.parquet  ground-truth anomaly labels (same rows in anomalies.json)
  labels/holidays.parquet   holiday dates in range; holiday effects are not anomalies
  labels/manifest.json      generator config and table specs (ground truth, not for detectors)
"""

import json
from collections import Counter
from dataclasses import asdict
from datetime import date, timedelta
from pathlib import Path

import duckdb
import holidays as holidays_lib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .anomalies import ANOMALY_TYPES, AnomalyLabel, plan_anomalies
from .config import GeneratorConfig
from .spec import make_table_specs
from .tables import (
    apply_schema_changes,
    build_raw_table,
    daily_counts,
    removed_columns,
    schema_history,
)

WAREHOUSE_FILE = "warehouse.duckdb"
LABEL_SCHEMA = pa.schema(
    [
        ("anomaly_id", pa.string()),
        ("table", pa.string()),
        ("type", pa.string()),
        ("start_date", pa.date32()),
        ("end_date", pa.date32()),
        ("column", pa.string()),
        ("magnitude", pa.float64()),
        ("old_name", pa.string()),
        ("new_name", pa.string()),
        ("old_type", pa.string()),
        ("new_type", pa.string()),
    ]
)
HISTORY_SCHEMA = pa.schema(
    [
        ("table_name", pa.string()),
        ("column_name", pa.string()),
        ("data_type", pa.string()),
        ("ordinal_position", pa.int64()),
        ("valid_from", pa.date32()),
        ("valid_to", pa.date32()),
    ]
)


def holiday_calendar(cfg: GeneratorConfig) -> dict[date, str]:
    years = range(cfg.start_date.year, cfg.end_date.year + 1)
    cal = holidays_lib.country_holidays(cfg.country, years=years)
    return {d: name for d, name in sorted(cal.items()) if cfg.start_date <= d <= cfg.end_date}


def plan(cfg: GeneratorConfig):
    """Deterministic plan: table specs, anomaly labels, holidays and per-table raw rows.

    Returns (specs, labels, calendar, raw_tables) where raw_tables lazily yields
    (spec, table_labels, raw pyarrow table before schema changes).
    """
    days = [cfg.start_date + timedelta(days=i) for i in range(cfg.n_days)]
    cal = holiday_calendar(cfg)
    spec_seed, plan_seed, *table_seeds = np.random.SeedSequence(cfg.seed).spawn(2 + cfg.n_tables)
    specs = make_table_specs(
        cfg.n_tables, cfg.min_base_rows, cfg.max_base_rows, np.random.default_rng(spec_seed)
    )
    labels = plan_anomalies(
        specs,
        days,
        set(cal),
        cfg.anomalies_per_table,
        cfg.warmup_days,
        np.random.default_rng(plan_seed),
    )

    def raw_tables():
        for spec, seed in zip(specs, table_seeds, strict=True):
            rng = np.random.default_rng(seed)
            table_labels = [a for a in labels if a.table == spec.name]
            counts = daily_counts(spec, days, set(cal), table_labels, rng)
            yield spec, table_labels, build_raw_table(spec, days, counts, table_labels, rng)

    return specs, labels, cal, raw_tables()


def generate(cfg: GeneratorConfig, out_dir: Path) -> list[AnomalyLabel]:
    out_dir = Path(out_dir)
    labels_dir = out_dir / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / WAREHOUSE_FILE
    db_path.unlink(missing_ok=True)

    specs, labels, cal, raw_tables = plan(cfg)
    history: list[dict] = []
    with duckdb.connect(str(db_path)) as con:
        con.execute("CREATE SCHEMA archive")
        for spec, table_labels, raw in raw_tables:
            _write_table(con, spec.name, apply_schema_changes(raw, table_labels))
            archived = removed_columns(raw, table_labels)
            if archived is not None:
                _write_table(con, f"archive.{spec.name}", archived)
            history += schema_history(spec, table_labels, cfg.start_date, cfg.end_date)
        con.execute("CREATE SCHEMA meta")
        _write_table(con, "meta.schema_history", pa.Table.from_pylist(history, HISTORY_SCHEMA))

    _write_labels(labels_dir, labels, cal)
    manifest = {"config": cfg.to_dict(), "tables": [asdict(s) for s in specs]}
    (labels_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return labels


def _write_table(con: duckdb.DuckDBPyConnection, name: str, table: pa.Table) -> None:
    con.register("_incoming", table)
    con.execute(f"CREATE TABLE {name} AS SELECT * FROM _incoming")
    con.unregister("_incoming")


def _write_labels(labels_dir: Path, labels: list[AnomalyLabel], cal: dict[date, str]) -> None:
    records = [a.to_record() for a in labels]
    (labels_dir / "anomalies.json").write_text(json.dumps(records, indent=2))
    rows = [
        {**r, "start_date": a.start_date, "end_date": a.end_date}
        for r, a in zip(records, labels, strict=True)
    ]
    pq.write_table(pa.Table.from_pylist(rows, LABEL_SCHEMA), labels_dir / "anomalies.parquet")

    holidays = [{"date": d, "name": name} for d, name in cal.items()]
    (labels_dir / "holidays.json").write_text(
        json.dumps([{"date": h["date"].isoformat(), "name": h["name"]} for h in holidays], indent=2)
    )
    schema = pa.schema([("date", pa.date32()), ("name", pa.string())])
    pq.write_table(pa.Table.from_pylist(holidays, schema), labels_dir / "holidays.parquet")


def load_labels(out_dir: Path) -> list[dict]:
    return json.loads((Path(out_dir) / "labels" / "anomalies.json").read_text())


def summarize(out_dir: Path) -> str:
    out_dir = Path(out_dir)
    lines = [f"{'table':<24} {'rows':>10}  {'first_date':<10}  {'last_date':<10}"]
    total = 0
    with duckdb.connect(str(out_dir / WAREHOUSE_FILE), read_only=True) as con:
        tables = con.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main' ORDER BY table_name"
        ).fetchall()
        for (name,) in tables:
            rows, first, last = con.execute(
                f"SELECT count(*), min(event_date), max(event_date) FROM {name}"
            ).fetchone()
            total += rows
            lines.append(f"{name:<24} {rows:>10,}  {first}  {last}")
    lines.append(f"{'TOTAL':<24} {total:>10,}  ({len(tables)} tables)")

    counts = Counter(a["type"] for a in load_labels(out_dir))
    lines += ["", "Injected anomalies by type:"]
    lines += [f"  {t:<20} {counts.get(t, 0):>4}" for t in ANOMALY_TYPES]
    lines.append(f"  {'total':<20} {sum(counts.values()):>4}")
    n_holidays = len(json.loads((out_dir / "labels" / "holidays.json").read_text()))
    lines.append(f"\nHoliday dates labeled: {n_holidays}")
    return "\n".join(lines)
