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
    with pytest.raises(KeyError, match="unknown metric"):
        run_eval(MockClient(), [], metrics=["nope"])


def test_bundled_sample_dataset_runs():
    samples = load_dataset(SAMPLE_DATA)
    answers = {s.input: s.references[0] for s in samples}
    result = run_eval(MockClient(answers), samples, dataset_name="capitals")
    assert result.aggregates == {"exact_match": 1.0, "f1": 1.0}


# ---------- metric resolution and validation (day 3) ----------

from llmeval.metrics import (  # noqa: E402
    EmbeddingSimilarityMetric,
    Metric,
    MetricError,
    MetricRequirementError,
    Requirement,
)


class CountingMetric(Metric):
    name = "counting"

    def __init__(self, value=1.0):
        self.value = value
        self.batches = []

    def score(self, item):
        return self.value

    def score_batch(self, items):
        self.batches.append([i.sample_id for i in items])
        return [self.value] * len(items)


def test_missing_references_fail_before_any_model_call():
    model = MockClient(default="x")
    samples = [Sample(id="1", input="a", references=["x"]), Sample(id="2", input="b")]
    with pytest.raises(MetricRequirementError, match=r"exact_match needs references.*'2'"):
        run_eval(model, samples)
    assert model.calls == []


def test_context_requirement_is_checked():
    class Grounded(CountingMetric):
        name = "grounded"
        requires = frozenset({Requirement.CONTEXT})

    model = MockClient(default="x")
    with pytest.raises(MetricRequirementError, match="grounded needs context"):
        run_eval(model, [Sample(id="1", input="a")], metrics=[Grounded()])
    assert model.calls == []


def test_metrics_score_in_one_batch_and_skip_errored_samples():
    metric = CountingMetric(0.5)
    samples = [Sample(id="1", input="boom", references=["ok"]), Sample(id="2", input="a", references=["ok"]),
               Sample(id="3", input="b", references=["ok"])]
    result = run_eval(Flaky(), samples, metrics=[metric])
    assert metric.batches == [["2", "3"]]  # one call, errored sample not passed in
    assert [r.scores["counting"] for r in result.samples] == [0.0, 0.5, 0.5]
    assert result.aggregates["counting"] == pytest.approx(1 / 3)


def test_mixed_names_and_instances():
    result = run_eval(MockClient(default="the cat sat"), [Sample(id="1", input="q", references=["the cat sat"])],
                      metrics=["rouge_l", "bleu", EmbeddingSimilarityMetric("hashing")])
    assert result.aggregates == pytest.approx({"rouge_l": 1.0, "bleu": 1.0, "embedding_similarity": 1.0})


def test_dict_of_callables_still_works():
    result = run_eval(MockClient(default="abc"), [Sample(id="1", input="q", references=["xyz"])],
                      metrics={"same_len": lambda p, refs: float(len(p) == len(refs[0]))})
    assert result.aggregates == {"same_len": 1.0}


def test_duplicate_and_malformed_metric_args():
    with pytest.raises(ValueError, match="requested twice"):
        run_eval(MockClient(), [], metrics=["f1", "f1"])
    with pytest.raises(TypeError, match="not a single string"):
        run_eval(MockClient(), [], metrics="f1")
    with pytest.raises(TypeError, match="metric name or Metric"):
        run_eval(MockClient(), [], metrics=[42])
    with pytest.raises(TypeError, match="Metric or a callable"):
        run_eval(MockClient(), [], metrics={"x": 42})


def test_out_of_range_score_is_rejected():
    with pytest.raises(MetricError, match=r"counting returned 1\.5"):
        run_eval(MockClient(default="x"), [Sample(id="1", input="q", references=["x"])],
                 metrics=[CountingMetric(1.5)])


def test_metric_crash_is_wrapped_with_its_name():
    class Crashy(CountingMetric):
        name = "crashy"

        def score_batch(self, items):
            raise ZeroDivisionError("oops")

    with pytest.raises(MetricError, match="metric 'crashy' failed: ZeroDivisionError"):
        run_eval(MockClient(default="x"), [Sample(id="1", input="q", references=["x"])], metrics=[Crashy()])


def test_wrong_number_of_scores_is_rejected():
    class Short(CountingMetric):
        name = "short"

        def score_batch(self, items):
            return []

    with pytest.raises(MetricError, match="returned 0 scores for 1"):
        run_eval(MockClient(default="x"), [Sample(id="1", input="q", references=["x"])], metrics=[Short()])
