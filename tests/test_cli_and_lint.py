import subprocess
import sys
from pathlib import Path

from anomaly_detector.cli import main
from anomaly_detector.generator.anomalies import ANOMALY_TYPES

ROOT = Path(__file__).resolve().parents[1]


def test_generate_then_summary(tmp_path, capsys):
    out = tmp_path / "wh"
    main(["generate", "--out", str(out), "--tables", "4", "--days", "60", "--seed", "3"])
    generated = capsys.readouterr().out
    main(["summary", "--out", str(out)])
    summary = capsys.readouterr().out
    assert summary in generated
    assert "(4 tables)" in summary
    assert "2025-01-01  2025-03-01" in summary
    for kind in ANOMALY_TYPES:
        assert kind in summary
    assert (out / "labels" / "anomalies.parquet").exists()
    assert (out / "labels" / "holidays.parquet").exists()


def test_ruff_clean():
    ruff = Path(sys.executable).parent / "ruff"
    for args in (["check", "."], ["format", "--check", "."]):
        result = subprocess.run([ruff, *args], cwd=ROOT, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr
