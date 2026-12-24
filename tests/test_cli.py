import json
import subprocess
import sys
from pathlib import Path

import pytest

from llmeval.cli import EXIT_FAILED, EXIT_OK, EXIT_USAGE, main

ROOT = Path(__file__).parent.parent
MOCK_CONFIG = ROOT / "configs" / "capitals_mock.yaml"


def run_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir())


def test_run_writes_a_run_and_prints_scores(tmp_path, capsys):
    assert main(["run", str(MOCK_CONFIG), "--output-dir", str(tmp_path)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "exact_match  0.3750" in out  # 3 of 8 right: Sydney is wrong for Australia
    (run_dir,) = run_dirs(tmp_path)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["command"][:2] == ["llmeval", "run"]


def test_dry_run_writes_nothing(tmp_path, capsys):
    assert main(["run", str(MOCK_CONFIG), "--dry-run", "--output-dir", str(tmp_path)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "8 of 8 samples" in out and "not contacted" in out and "| Q: What is the capital of France?" in out
    assert list(tmp_path.iterdir()) == []


def test_set_overrides_reach_the_run(tmp_path, capsys):
    main(["run", str(MOCK_CONFIG), "--output-dir", str(tmp_path), "--set", "dataset.limit=2", "--set", "name=two"])
    (run_dir,) = run_dirs(tmp_path)
    assert run_dir.name.startswith("two-")
    assert json.loads((run_dir / "manifest.json").read_text())["dataset"]["n_used"] == 2


def test_compare_two_runs(tmp_path, capsys):
    main(["run", str(MOCK_CONFIG), "--output-dir", str(tmp_path), "--set", "model.spec=echo", "--set", "name=a"])
    main(["run", str(MOCK_CONFIG), "--output-dir", str(tmp_path), "--set", "name=b"])
    a, b = run_dirs(tmp_path)
    capsys.readouterr()
    assert main(["compare", str(a), str(b)]) == EXIT_OK
    assert "+0.3750" in capsys.readouterr().out
    assert main(["compare", str(a), str(b), "--json"]) == EXIT_OK
    data = json.loads(capsys.readouterr().out)
    assert data["n_paired"] == 8 and data["model_a"] == "echo"
    em = next(m for m in data["metrics"] if m["metric"] == "exact_match")
    assert em["ci"]["low"] <= em["delta"] <= em["ci"]["high"] and 0 < em["p_value"] <= 1
    assert main(["compare", str(a), str(b), "--confidence", "0.9", "--seed", "4", "--json"]) == EXIT_OK
    assert json.loads(capsys.readouterr().out)["confidence"] == 0.9


def test_power_command(tmp_path, capsys):
    main(["run", str(MOCK_CONFIG), "--output-dir", str(tmp_path), "--set", "model.spec=echo", "--set", "name=a"])
    main(["run", str(MOCK_CONFIG), "--output-dir", str(tmp_path), "--set", "name=b"])
    a, b = run_dirs(tmp_path)
    capsys.readouterr()
    assert main(["power", str(a), str(b), "--sizes", "50", "500"]) == EXIT_OK
    out = capsys.readouterr().out
    assert "MDE / CI half-width" in out and "exact_match" in out
    assert main(["power", str(a), str(b), "--sizes", "50", "--resample", "200"]) == EXIT_OK
    assert "MDE (resampled)" in capsys.readouterr().out
    assert main(["power", str(a), "--resample", "200"]) == EXIT_USAGE
    capsys.readouterr()
    assert main(["power", str(a), "--json"]) == EXIT_OK
    data = json.loads(capsys.readouterr().out)
    assert data["run_b"] is None and [r["n"] for r in data["metrics"][0]["rows"]] == [50, 200, 1000]


def test_run_prints_bootstrap_intervals(tmp_path, capsys):
    assert main(["run", str(MOCK_CONFIG), "--output-dir", str(tmp_path)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "95% CI (n=8;" in out and "exact_match  0.3750  [0.1368, 0.6943]" in out  # Wilson, 3 of 8


@pytest.mark.parametrize("args", [["--confidence", "1.5"], ["--n-resamples", "1"]])
def test_compare_rejects_bad_stat_options(tmp_path, args):
    with pytest.raises(SystemExit) as exc:
        main(["compare", str(tmp_path), str(tmp_path), *args])
    assert exc.value.code == EXIT_USAGE


@pytest.mark.parametrize("args, code, msg", [
    (["--set", "metrics.0=nope"], EXIT_USAGE, "unknown metric"),
    (["--set", "model.kwargs.api_key=sk-x"], EXIT_USAGE, "credentials"),
    (["--set", "dataset.path=missing.jsonl"], EXIT_USAGE, "dataset not found"),
    (["--set", "template=Q: {question}"], EXIT_USAGE, "unknown fields"),
    (["--set", "badformat"], EXIT_USAGE, "key.path=value"),
])
def test_config_problems_exit_2_with_a_message(tmp_path, capsys, args, code, msg):
    assert main(["run", str(MOCK_CONFIG), "--output-dir", str(tmp_path), *args]) == code
    assert msg in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_missing_api_key_is_a_usage_error(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    code = main(["run", str(MOCK_CONFIG), "--output-dir", str(tmp_path), "--set", "model.spec=openai:gpt-4o-mini",
                 "--set", "model.kwargs={}"])
    assert code == EXIT_USAGE and "OPENAI_API_KEY" in capsys.readouterr().err


def test_compare_on_a_broken_run_exits_1(tmp_path, capsys):
    (tmp_path / "half").mkdir()
    assert main(["compare", str(tmp_path / "half"), str(tmp_path / "half")]) == EXIT_FAILED
    assert "not a complete run" in capsys.readouterr().err


def test_metrics_command_lists_builtins(capsys):
    assert main(["metrics"]) == EXIT_OK
    assert {"bleu", "exact_match", "rouge_l"} <= set(capsys.readouterr().out.split())


def test_failed_samples_warn_on_stderr(tmp_path, capsys, monkeypatch):
    from llmeval.models import ModelClient

    class Down(ModelClient):
        name = "down"

        def complete(self, prompt, params=None):
            raise ConnectionError("unreachable")

    monkeypatch.setattr("llmeval.experiment.make_client", lambda *a, **k: Down())
    assert main(["run", str(MOCK_CONFIG), "--output-dir", str(tmp_path)]) == EXIT_OK
    assert "8 sample(s) failed" in capsys.readouterr().err


def test_python_dash_m_entry_point():
    out = subprocess.run([sys.executable, "-m", "llmeval", "--version"], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0 and out.stdout.startswith("llmeval ")
