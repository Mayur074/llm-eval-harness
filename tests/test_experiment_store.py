import json
from pathlib import Path

import pytest
import yaml

from llmeval.config import RunConfigError, parse_config
from llmeval.datasets import DatasetError
from llmeval.experiment import plan_run, run_from_config, select_samples
from llmeval.metrics import MetricRequirementError
from llmeval.models import Completion, MockClient, ModelClient
from llmeval.store import RunStoreError, load_run, save_run
from llmeval.types import Sample

DATA = Path(__file__).parent.parent / "data" / "samples" / "capitals.jsonl"


def config(**changes):
    raw = {"name": "t", "model": {"spec": "echo"}, "dataset": {"path": str(DATA)},
           "metrics": ["exact_match", "f1"], **changes}
    return parse_config(raw, Path("."))


# --- sample selection -------------------------------------------------------

SAMPLES = [Sample(id=str(i), input=f"q{i}") for i in range(20)]


def test_select_first_n_without_shuffle():
    assert [s.id for s in select_samples(SAMPLES, 3, False, 0)] == ["0", "1", "2"]


def test_select_shuffled_subset_is_seeded_and_in_file_order():
    a = select_samples(SAMPLES, 5, True, 42)
    b = select_samples(SAMPLES, 5, True, 42)
    c = select_samples(SAMPLES, 5, True, 43)
    assert [s.id for s in a] == [s.id for s in b]
    assert [s.id for s in a] != [s.id for s in c]
    assert [int(s.id) for s in a] == sorted(int(s.id) for s in a)


@pytest.mark.parametrize("limit", [None, 20, 100])
def test_limit_at_or_above_size_keeps_everything(limit):
    assert len(select_samples(SAMPLES, limit, True, 0)) == 20


# --- running ----------------------------------------------------------------

def test_run_from_config_with_injected_client_records_manifest():
    model = MockClient({"What is the capital of France?": "Paris"}, name="mock:t")
    record = run_from_config(config(), client=model, command=["llmeval", "run", "x.yaml"])
    m = record.manifest
    assert record.result.aggregates["exact_match"] == pytest.approx(1 / 8)
    assert m.model_name == "mock:t" and m.run_id.startswith("t-") and m.run_id.endswith(m.config_hash[:8])
    assert m.dataset.n_total == m.dataset.n_used == 8 and len(m.dataset.sha256) == 64
    assert m.command == ["llmeval", "run", "x.yaml"]
    assert m.duration_s is not None and m.duration_s >= 0
    assert m.finished_at >= m.started_at
    assert m.packages["pydantic"] and "random" in m.seeded


def test_injected_client_is_not_closed_but_owned_client_is(monkeypatch):
    closed = []

    class Closing(MockClient):
        def close(self):
            closed.append(self.name)

    run_from_config(config(), client=Closing(name="injected"))
    assert closed == []
    monkeypatch.setattr("llmeval.experiment.make_client", lambda *a, **k: Closing(name="owned"))
    run_from_config(config())
    assert closed == ["owned"]


def test_owned_client_is_closed_even_when_the_run_fails(monkeypatch):
    closed = []

    class Exploding(ModelClient):
        name = "boom"

        def complete(self, prompt, params=None):
            return Completion(text="x")

        def close(self):
            closed.append(True)

    monkeypatch.setattr("llmeval.experiment.make_client", lambda *a, **k: Exploding())
    monkeypatch.setattr("llmeval.experiment.run_eval", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
    with pytest.raises(RuntimeError):
        run_from_config(config())
    assert closed == [True]


def test_shuffled_subset_ids_are_identified_in_manifest():
    a = run_from_config(config(dataset={"path": str(DATA), "limit": 3, "shuffle": True}, seed=1))
    b = run_from_config(config(dataset={"path": str(DATA), "limit": 3, "shuffle": True}, seed=2))
    assert a.manifest.dataset.n_used == 3
    assert a.manifest.dataset.sample_ids_hash != b.manifest.dataset.sample_ids_hash


def test_requirements_are_checked_before_the_model_is_built(tmp_path, monkeypatch):
    data = tmp_path / "d.jsonl"
    data.write_text('{"id": "1", "input": "q"}\n')  # no references
    monkeypatch.setattr("llmeval.experiment.make_client", lambda *a, **k: pytest.fail("model was built"))
    with pytest.raises(MetricRequirementError):
        run_from_config(config(dataset={"path": str(data)}))


def test_empty_dataset_is_an_error(tmp_path):
    data = tmp_path / "d.jsonl"
    data.write_text("\n")
    with pytest.raises(DatasetError, match="no samples"):
        plan_run(config(dataset={"path": str(data)}))


def test_bad_metric_params_and_model_kwargs_become_config_errors():
    with pytest.raises(RunConfigError, match="metric 'f1': bad params"):
        plan_run(config(metrics=[{"name": "f1", "params": {"nope": 1}}]))
    with pytest.raises(RunConfigError, match="bad kwargs"):
        run_from_config(config(model={"spec": "mock:x", "kwargs": {"bogus": 1}}))


def test_plan_run_makes_no_calls_and_shows_first_prompt(monkeypatch):
    monkeypatch.setattr("llmeval.experiment.make_client", lambda *a, **k: pytest.fail("model was built"))
    plan = plan_run(config(template="Q: {input}\nA:", dataset={"path": str(DATA), "limit": 2}))
    assert plan.n_total == 8 and plan.n_selected == 2
    assert plan.first_prompt == "Q: What is the capital of France?\nA:"
    assert plan.metrics == ["exact_match", "f1"]


# --- store ------------------------------------------------------------------

def test_save_and_load_round_trip(tmp_path):
    record = run_from_config(config(metrics=["f1", {"name": "f1", "as": "f1_b"}]),
                             client=MockClient(default="Paris"))
    run_dir = save_run(record, tmp_path)
    assert sorted(p.name for p in run_dir.iterdir()) == ["config.yaml", "manifest.json", "samples.jsonl",
                                                        "summary.json"]
    loaded = load_run(run_dir)
    assert loaded.result == record.result
    assert loaded.manifest == record.manifest
    assert loaded.config.config_hash() == record.config.config_hash()
    assert "as: f1_b" in (run_dir / "config.yaml").read_text()


def test_saved_files_are_plain_and_readable(tmp_path):
    run_dir = save_run(run_from_config(config()), tmp_path)
    lines = (run_dir / "samples.jsonl").read_text().splitlines()
    assert len(lines) == 8 and json.loads(lines[0])["sample_id"] == "cap-1"
    assert "samples" not in json.loads((run_dir / "summary.json").read_text())
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["name"] == "t"


def test_template_file_config_round_trips(tmp_path):
    (tmp_path / "p.txt").write_text("Q: {input}")
    raw = {"name": "t", "model": {"spec": "echo"}, "dataset": {"path": str(DATA)}, "metrics": ["f1"],
           "template_file": "p.txt"}
    record = run_from_config(parse_config(raw, tmp_path))
    assert load_run(save_run(record, tmp_path / "runs")).config.template == "Q: {input}"


def test_same_run_id_twice_gets_a_suffix(tmp_path):
    record = run_from_config(config())
    first = save_run(record, tmp_path)
    second = save_run(record, tmp_path)
    third = save_run(record, tmp_path)
    assert second.name == f"{first.name}-2" and third.name == f"{first.name}-3"


def test_failed_save_leaves_no_directory(tmp_path, monkeypatch):
    record = run_from_config(config())

    def broken(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr("llmeval.store.yaml.safe_dump", broken)
    with pytest.raises(OSError):
        save_run(record, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_save_defaults_to_config_output_dir(tmp_path):
    record = run_from_config(config(output_dir=str(tmp_path / "out")))
    assert save_run(record).parent == tmp_path / "out"


def test_load_run_errors(tmp_path):
    with pytest.raises(RunStoreError, match="not found"):
        load_run(tmp_path / "missing")
    run_dir = save_run(run_from_config(config()), tmp_path)
    (run_dir / "summary.json").unlink()
    with pytest.raises(RunStoreError, match="missing"):
        load_run(run_dir)


def test_load_run_detects_truncated_samples(tmp_path):
    run_dir = save_run(run_from_config(config()), tmp_path)
    lines = (run_dir / "samples.jsonl").read_text().splitlines()
    (run_dir / "samples.jsonl").write_text("\n".join(lines[:5]) + "\n")
    with pytest.raises(RunStoreError, match="manifest says 8 samples, found 5"):
        load_run(run_dir)


def test_load_run_reports_bad_sample_line(tmp_path):
    run_dir = save_run(run_from_config(config()), tmp_path)
    with open(run_dir / "samples.jsonl", "a") as f:
        f.write('{"sample_id": "x"}\n')
    with pytest.raises(RunStoreError, match="line 9"):
        load_run(run_dir)
