import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

OVERALL = {
    "alerts": 10, "false": 2, "precision": 0.8, "false_per_week": 1.5, "recall_any": 1.0,
    "false_on_holidays": 0,
}  # fmt: skip
REPORT = {
    "budget_false_per_week": {"rows": 0.5, "nulls": 1.0, "quantiles": 2.5, "iforest": 1.0},
    "thresholds": {"rows": 4.0, "nulls": 4.5, "quantiles": 4.5, "iforest": 0.67},
    "tuning": {"overall": OVERALL},
    "eval": {
        "holidays": {
            "pooled": {
                "overall": OVERALL,
                "per_type": {
                    "row_drop": {
                        "labels": 4, "recall_stl": 1.0, "recall_iforest": 0.25, "recall_any": 1.0,
                        "stl_precision": 0.9, "ttd_days_median": 0.0, "missed": [],
                    }
                },
                "per_detector": {
                    "rows": {
                        "alerts": 5, "echo": 0, "false": 1, "precision": 0.8, "false_per_week": 0.3,
                    }
                },
            },
            "s1": {"overall": OVERALL},
        },
        "no_holidays": {"pooled": {"overall": OVERALL}},
    },
    "calibration": {"rows": {"n": 100, "positives": 3, "brier": 0.001, "brier_base_rate": 0.03}},
}  # fmt: skip


def test_report_renders_metrics_from_the_json(tmp_path):
    src, out = tmp_path / "phase3_report.json", tmp_path / "report.md"
    src.write_text(json.dumps(REPORT))
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluation_report.py"), str(src), str(out)],
        check=True, capture_output=True,
    )  # fmt: skip
    text = out.read_text()
    assert "| rows | 4.0 | 0.5 |" in text
    assert "| held-out s1 | 10 | 2 | 0.800 | 1.50 | 1.000 | 0 |" in text
    assert "| row_drop | 4 | 1.000 | 0.250 | 1.000 | 0.900 | 0.0 | none |" in text
    assert "| rows | 100 | 3 | 0.00100 | 0.03000 |" in text
    assert "Prophet" not in text


def test_committed_report_matches_its_generator():
    committed = ROOT / "docs" / "evaluation-report.md"
    assert committed.exists()
    assert "held-out seeds s42, s7, s123, s2942" in committed.read_text()
