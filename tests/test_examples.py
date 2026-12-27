"""The examples run as written, so the README and docs can't point at broken code."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent


def run_example(name: str, *args: str) -> str:
    done = subprocess.run([sys.executable, str(ROOT / "examples" / name), *args], capture_output=True, text=True,
                          cwd=ROOT, timeout=120)
    assert done.returncode == 0, done.stderr
    return done.stdout


def test_score_agent_outputs():
    out = run_example("score_agent_outputs.py")
    assert "single-agent  exact_match 0.890" in out
    assert "paired sign-flip test, n = 200" in out and "gate: pass" in out


def test_custom_metric_and_report(tmp_path):
    out = run_example("custom_metric_and_report.py", str(tmp_path))
    assert "abs_error_score" in out and "is_integer         1.000" in out
    (report,) = tmp_path.glob("*/report.html")
    assert "abs_error_score" in report.read_text(encoding="utf-8")
