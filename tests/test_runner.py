from pathlib import Path

import pytest

from llmeval import load_dataset, run_eval
from llmeval.models import Completion, MockClient, ModelClient
from llmeval.types import Sample

SAMPLE_DATA = Path(__file__).parent.parent / "data" / "samples" / "capitals.jsonl"


def test_run_eval_scores_and_aggregates():
    samples = [
        Sample(id="1", input="Capital of France?", references=["Paris"]),
        Sample(id="2", input="Capital of Japan?", references=["Tokyo"]),
    ]
    model = MockClient({"Capital of France?": "Paris", "Capital of Japan?": "Kyoto"})
    result = run_eval(model, samples)
    assert result.aggregates["exact_match"] == 0.5
    assert [r.scores["exact_match"] for r in result.samples] == [1.0, 0.0]
    assert result.n_errors == 0


def test_template_is_applied():
    model = MockClient(default="x")
    run_eval(model, [Sample(id="1", input="hi", references=["x"])], template="Q: {input}\nA:")
    assert model.calls == ["Q: hi\nA:"]


class Flaky(ModelClient):
    name = "flaky"

    def complete(self, prompt, params=None):
        if "boom" in prompt:
            raise TimeoutError("took too long")
        return Completion(text="ok")


def test_errors_are_recorded_and_scored_zero():
    samples = [Sample(id="1", input="boom", references=["ok"]), Sample(id="2", input="fine", references=["ok"])]
    result = run_eval(Flaky(), samples)
    assert result.n_errors == 1
    assert result.samples[0].error.startswith("TimeoutError")
    assert result.aggregates["exact_match"] == 0.5


def test_unknown_metric():
    with pytest.raises(KeyError, match="unknown metrics"):
        run_eval(MockClient(), [], metrics=["nope"])


def test_bundled_sample_dataset_runs():
    samples = load_dataset(SAMPLE_DATA)
    answers = {s.input: s.references[0] for s in samples}
    result = run_eval(MockClient(answers), samples, dataset_name="capitals")
    assert result.aggregates == {"exact_match": 1.0, "f1": 1.0}
