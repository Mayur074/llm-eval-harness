"""Scoring outputs made outside the harness: score_outputs, load_predictions, llmeval score."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from llmeval import (
    Prediction,
    Sample,
    compare_runs,
    load_config,
    load_run,
    run_eval,
    save_run,
    score_from_config,
    score_outputs,
)
from llmeval.cli import EXIT_OK, EXIT_USAGE, main
from llmeval.models import ConfigError, MockClient, make_client
from llmeval.outputs import MISSING_ERROR, PredictionsError, align_predictions, load_predictions

ROOT = Path(__file__).parent.parent
CONFIG = ROOT / "configs" / "capitals_external.yaml"
PREDICTIONS = ROOT / "data" / "samples" / "capitals_predictions.jsonl"

SAMPLES = [
    Sample(id="a", input="2+2", references=["4"], metadata={"op": "add"}),
    Sample(id="b", input="3*3", references=["9"], metadata={"op": "mul"}),
    Sample(id="c", input="capital of France", references=["Paris"]),
]


def write_jsonl(path: Path, rows: list) -> Path:
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows), encoding="utf-8")
    return path


# --- score_outputs ---------------------------------------------------------------------------------------------

def test_dict_of_outputs_scores_like_run_eval():
    outputs = {"a": "4", "b": "6", "c": "Paris"}
    scored = score_outputs(SAMPLES, outputs, ["exact_match", "f1"], model_name="external:x", dataset_name="toy")
    answers = {"2+2": "4", "3*3": "6", "capital of France": "Paris"}
    called = run_eval(MockClient(answers), SAMPLES, ["exact_match", "f1"], dataset_name="toy")
    assert scored.aggregates == called.aggregates
    assert [s.scores for s in scored.samples] == [s.scores for s in called.samples]
    assert scored.model_name == "external:x" and scored.dataset_name == "toy"
    assert scored.samples[0].metadata == {"op": "add"}  # kept for report slices


def test_results_come_back_in_sample_order_whatever_the_input_order():
    preds = [Prediction(sample_id="c", output="Paris"), Prediction(sample_id="a", output="4"),
             Prediction(sample_id="b", output="9")]
    result = score_outputs(SAMPLES, preds, ["exact_match"])
    assert [s.sample_id for s in result.samples] == ["a", "b", "c"]
    assert result.aggregates["exact_match"] == 1.0


def test_errored_predictions_score_zero_on_every_metric():
    preds = [Prediction(sample_id="a", output="4"), Prediction(sample_id="b", output="9", error="Timeout"),
             Prediction(sample_id="c", output="Paris")]
    result = score_outputs(SAMPLES, preds, ["exact_match", "f1"])
    assert result.samples[1].scores == {"exact_match": 0.0, "f1": 0.0}  # the output is ignored once it errored
    assert result.n_errors == 1
    assert result.aggregates["exact_match"] == pytest.approx(2 / 3)


def test_missing_predictions_raise_by_default():
    with pytest.raises(PredictionsError, match="1 of 3 samples have no prediction"):
        score_outputs(SAMPLES, {"a": "4", "b": "9"})


def test_missing_predictions_can_score_zero_instead():
    result = score_outputs(SAMPLES, {"a": "4", "b": "9"}, ["exact_match"], on_missing="zero")
    assert result.samples[2].error == MISSING_ERROR
    assert result.aggregates["exact_match"] == pytest.approx(2 / 3)  # skipping a hard sample doesn't help


def test_unknown_ids_are_an_error():
    with pytest.raises(PredictionsError, match="not in the dataset"):
        score_outputs(SAMPLES, {"a": "4", "b": "9", "c": "Paris", "zzz": "?"})


def test_known_ids_allow_predictions_for_samples_outside_a_subset():
    result = score_outputs(SAMPLES[:2], {"a": "4", "b": "9", "c": "Paris"}, ["exact_match"],
                           known_ids={"a", "b", "c"})
    assert len(result.samples) == 2 and result.aggregates["exact_match"] == 1.0


def test_duplicate_predictions_and_duplicate_sample_ids_are_rejected():
    dup = [Prediction(sample_id="a", output="4"), Prediction(sample_id="a", output="5")]
    with pytest.raises(PredictionsError, match="duplicate prediction"):
        align_predictions(SAMPLES[:1], dup)
    with pytest.raises(PredictionsError, match="duplicate sample ids"):
        align_predictions([SAMPLES[0], SAMPLES[0]], {"a": "4"})


def test_bad_arguments():
    with pytest.raises(PredictionsError, match="must be a string"):
        score_outputs(SAMPLES[:1], {"a": 4})
    with pytest.raises(ValueError, match="on_missing"):
        align_predictions(SAMPLES, {}, on_missing="skip")  # type: ignore[arg-type]
    with pytest.raises(PredictionsError, match="Prediction objects"):
        align_predictions(SAMPLES, [{"sample_id": "a", "output": "4"}])  # type: ignore[list-item]


def test_metric_requirements_are_checked_before_scoring():
    no_refs = [Sample(id="x", input="hi")]
    with pytest.raises(ValueError, match="references"):
        score_outputs(no_refs, {"x": "hello"}, ["exact_match"])


def test_stats_only_when_the_predictions_carry_usage():
    plain = score_outputs(SAMPLES, {"a": "4", "b": "9", "c": "Paris"}, ["exact_match"])
    assert plain.stats is None
    preds = [Prediction(sample_id=s.id, output=r, latency_s=lat, input_tokens=100, output_tokens=10)
             for s, r, lat in zip(SAMPLES, ["4", "9", "Paris"], [1.0, 2.0, 3.0], strict=True)]
    with_usage = score_outputs(SAMPLES, preds, ["exact_match"])
    assert with_usage.stats is not None
    assert with_usage.stats.input_tokens == 300 and with_usage.stats.end_to_end.p50 == pytest.approx(2.0)
    assert with_usage.stats.throughput_per_s == 0.0  # no wall time given, so no made-up throughput
    timed = score_outputs(SAMPLES, preds, ["exact_match"], wall_time_s=3.0)
    assert timed.stats.throughput_per_s == pytest.approx(1.0)


def test_empty_dataset_gives_zero_aggregates_like_run_eval():
    result = score_outputs([], {}, ["exact_match"])
    assert result.aggregates == {"exact_match": 0.0} and result.samples == []


# --- load_predictions ------------------------------------------------------------------------------------------

def test_load_predictions_accepts_aliases_and_optional_fields(tmp_path):
    path = write_jsonl(tmp_path / "p.jsonl", [
        {"id": 1, "output": "4", "latency_s": 0.5, "input_tokens": 10},
        {"sample_id": "b", "prediction": "9"},
        "",
        {"id": "c", "response": "Paris", "retries": 2},
        {"id": "d", "error": "agent crashed"},
    ])
    preds = load_predictions(path)
    assert [p.sample_id for p in preds] == ["1", "b", "c", "d"]  # ids are strings, like dataset ids
    assert preds[0].latency_s == 0.5 and preds[0].input_tokens == 10
    assert preds[2].retries == 2
    assert preds[3].output == "" and preds[3].error == "agent crashed"


@pytest.mark.parametrize(("row", "message"), [
    ("{not json", "invalid JSON"),
    ('["a", "b"]', "expected a JSON object"),
    ({"output": "4"}, "missing 'id'"),
    ({"id": "a"}, "missing 'output'"),
    ({"id": "a", "output": 4}, "must be a string"),
    ({"id": "a", "output": "4", "latency_s": "fast"}, "latency_s"),
])
def test_load_predictions_names_the_bad_line(tmp_path, row, message):
    path = write_jsonl(tmp_path / "p.jsonl", [{"id": "ok", "output": "x"}, row])
    with pytest.raises(PredictionsError, match=message) as err:
        load_predictions(path)
    assert "p.jsonl:2" in str(err.value)


def test_load_predictions_rejects_duplicates_empty_and_missing_files(tmp_path):
    dup = write_jsonl(tmp_path / "d.jsonl", [{"id": "a", "output": "1"}, {"id": "a", "output": "2"}])
    with pytest.raises(PredictionsError, match="duplicate id 'a' \\(first on line 1\\)"):
        load_predictions(dup)
    with pytest.raises(PredictionsError, match="no predictions"):
        load_predictions(write_jsonl(tmp_path / "e.jsonl", [""]))
    with pytest.raises(PredictionsError, match="not found"):
        load_predictions(tmp_path / "nope.jsonl")


# --- configs, the store and the CLI ----------------------------------------------------------------------------

def test_external_spec_has_no_client():
    with pytest.raises(ConfigError, match="llmeval score"):
        make_client("external:my-agent")


def test_score_from_config_records_the_predictions_file(tmp_path):
    record = score_from_config(load_config(CONFIG), PREDICTIONS)
    assert record.result.model_name == "external:capitals-fixture"
    assert record.result.n_errors == 1  # cap-6 ran out of budget
    assert record.result.aggregates["exact_match"] == 0.5
    info = record.manifest.predictions
    assert info is not None and info.n_rows == 8 and info.n_missing == 0 and len(info.sha256) == 64
    assert Path(info.path).is_absolute()
    loaded = load_run(save_run(record, tmp_path))
    assert loaded.manifest.predictions == info
    assert loaded.result.aggregates == record.result.aggregates


def test_scored_runs_compare_like_any_other_run():
    config = load_config(CONFIG)
    a = score_from_config(config, PREDICTIONS)
    b = score_from_config(config, PREDICTIONS)
    comparison = compare_runs(a, b)
    assert all(m.delta == 0.0 for m in comparison.metrics)


def test_subset_ignores_predictions_outside_it(tmp_path):
    record = score_from_config(load_config(CONFIG, ["dataset.limit=3"]), PREDICTIONS)
    assert [s.sample_id for s in record.result.samples] == ["cap-1", "cap-2", "cap-3"]


def test_cli_score(tmp_path, capsys):
    assert main(["score", str(CONFIG), "--predictions", str(PREDICTIONS), "--output-dir", str(tmp_path)]) == EXIT_OK
    out = capsys.readouterr().out
    assert "exact_match  0.5000" in out and "samples/s" not in out
    (run_dir,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["command"][:2] == ["llmeval", "score"] and manifest["predictions"]["n_rows"] == 8


def test_cli_score_missing_predictions(tmp_path, capsys):
    partial = write_jsonl(tmp_path / "p.jsonl", [{"id": "cap-1", "output": "Paris"}])
    assert main(["score", str(CONFIG), "--predictions", str(partial), "--output-dir", str(tmp_path)]) == EXIT_USAGE
    assert "7 of 8 samples have no prediction" in capsys.readouterr().err
    assert main(["score", str(CONFIG), "--predictions", str(partial), "--missing", "zero",
                 "--output-dir", str(tmp_path / "runs")]) == EXIT_OK
    captured = capsys.readouterr()
    assert "exact_match  0.1250" in captured.out and "7 sample(s) had no prediction" in captured.err


def test_cli_run_refuses_an_external_config(capsys):
    assert main(["run", str(CONFIG)]) == EXIT_USAGE
    assert "llmeval score" in capsys.readouterr().err


def _score_into_closed_pipe(tmp_path: Path, unbuffered: bool) -> subprocess.CompletedProcess:
    # `true` exits without reading, long before the CLI has started, so the output hits a closed pipe
    # (what `llmeval score ... | head -1` does once head has its line).
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUNBUFFERED"}
    if unbuffered:
        env["PYTHONUNBUFFERED"] = "1"
    cmd = (f'"{sys.executable}" -m llmeval score "{CONFIG}" --predictions "{PREDICTIONS}" '
           f'--output-dir "{tmp_path}" | true; echo "exit=${{PIPESTATUS[0]}}" >&2')
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=60, env=env)


def test_cli_output_into_a_closed_pipe_exits_quietly(tmp_path):
    # Buffered stdout (the default for a pipe): the command finishes, the flush hits the closed pipe,
    # and the command's own exit code is kept.
    done = _score_into_closed_pipe(tmp_path, unbuffered=False)
    assert "Traceback" not in done.stderr and "BrokenPipeError" not in done.stderr
    assert "exit=0" in done.stderr
    assert len([p for p in tmp_path.iterdir() if p.is_dir()]) == 1  # the run was still saved


def test_cli_pipe_closed_mid_command_reports_failure(tmp_path):
    # Unbuffered: the first print fails mid-command, so there is no result to vouch for.
    done = _score_into_closed_pipe(tmp_path, unbuffered=True)
    assert "Traceback" not in done.stderr and "BrokenPipeError" not in done.stderr
    assert "exit=1" in done.stderr
