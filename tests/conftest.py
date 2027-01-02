import json
import os
from datetime import date

import duckdb
import pytest

from anomaly_detector.generator.config import GeneratorConfig
from anomaly_detector.generator.warehouse import WAREHOUSE_FILE, generate

os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")

# Override to check the statistical tolerances hold beyond the default seed.
CFG = GeneratorConfig(seed=int(os.environ.get("GENERATOR_TEST_SEED", "42")))


@pytest.fixture(scope="session")
def warehouse(tmp_path_factory):
    out = tmp_path_factory.mktemp("warehouse")
    generate(CFG, out)
    return out


@pytest.fixture(scope="session")
def con(warehouse):
    with duckdb.connect(str(warehouse / WAREHOUSE_FILE), read_only=True) as c:
        yield c


@pytest.fixture(scope="session")
def labels(warehouse):
    records = json.loads((warehouse / "labels" / "anomalies.json").read_text())
    for r in records:
        r["start_date"] = date.fromisoformat(r["start_date"])
        r["end_date"] = date.fromisoformat(r["end_date"])
    return records


@pytest.fixture(scope="session")
def manifest(warehouse):
    return json.loads((warehouse / "labels" / "manifest.json").read_text())


@pytest.fixture(scope="session")
def holiday_dates(warehouse):
    raw = json.loads((warehouse / "labels" / "holidays.json").read_text())
    return {date.fromisoformat(h["date"]) for h in raw}


def daily_counts(con, table: str) -> dict[date, int]:
    rows = con.execute(f"SELECT event_date, count(*) FROM {table} GROUP BY 1").fetchall()
    return dict(rows)


def table_columns(con, table: str) -> dict[str, str]:
    rows = con.execute(
        "SELECT column_name, data_type FROM information_schema.columns "
        "WHERE table_schema = 'main' AND table_name = ?",
        [table],
    ).fetchall()
    return dict(rows)
