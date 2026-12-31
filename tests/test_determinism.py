import duckdb
import pytest

from anomaly_detector.generator.config import GeneratorConfig
from anomaly_detector.generator.warehouse import WAREHOUSE_FILE, generate

SMALL = GeneratorConfig(n_tables=3, n_days=60)


def snapshot(out):
    with duckdb.connect(str(out / WAREHOUSE_FILE), read_only=True) as con:
        names = [
            f"{s}.{t}"
            for s, t in con.execute(
                "SELECT table_schema, table_name FROM information_schema.tables ORDER BY 1, 2"
            ).fetchall()
        ]
        tables = {n: con.sql(f"SELECT * FROM {n} ORDER BY ALL").to_arrow_table() for n in names}
    labels = {p.name: p.read_bytes() for p in sorted((out / "labels").iterdir())}
    return tables, labels


def test_same_seed_gives_identical_output(tmp_path):
    generate(SMALL, tmp_path / "a")
    generate(SMALL, tmp_path / "b")
    assert snapshot(tmp_path / "a") == snapshot(tmp_path / "b")


def test_different_seed_gives_different_output(tmp_path):
    generate(SMALL, tmp_path / "a")
    generate(GeneratorConfig(n_tables=3, n_days=60, seed=7), tmp_path / "b")
    assert snapshot(tmp_path / "a")[1] != snapshot(tmp_path / "b")[1]


def test_regenerating_into_same_dir_overwrites(tmp_path):
    generate(SMALL, tmp_path)
    first = snapshot(tmp_path)
    generate(SMALL, tmp_path)
    assert snapshot(tmp_path) == first


@pytest.mark.parametrize(
    "kwargs",
    [{"n_tables": 0}, {"n_tables": 51}, {"n_days": 30}, {"min_base_rows": 0}],
)
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):  # noqa: PT011
        GeneratorConfig(**kwargs)
