import logging

import pytest

from llmeval.metrics import (
    FunctionMetric,
    Metric,
    MetricInput,
    MetricRegistry,
    MetricRequirementError,
    Requirement,
    UnknownMetricError,
    check_requirements,
    check_score,
    list_metrics,
)
from llmeval.metrics import registry as registry_module
from llmeval.metrics.base import MetricError
from llmeval.types import Sample


class Constant(Metric):
    name = "constant"
    requires = frozenset()

    def __init__(self, value: float = 1.0) -> None:
        self.value = value

    def score(self, item: MetricInput) -> float:
        return self.value


class FakeEntryPoint:
    def __init__(self, name, target=None, error=None):
        self.name, self.value = name, f"fake.module:{name}"
        self._target, self._error = target, error

    def load(self):
        if self._error:
            raise self._error
        return self._target


def patch_entry_points(monkeypatch, eps):
    calls = []

    def fake(group):
        calls.append(group)
        return eps

    monkeypatch.setattr(registry_module, "entry_points", fake)
    return calls


def test_builtin_metrics_are_registered():
    assert {"exact_match", "f1", "bleu", "rouge_l", "rouge_1", "rouge_2", "embedding_similarity"} <= set(
        list_metrics()
    )


def test_register_create_and_kwargs():
    reg = MetricRegistry(entry_point_group=None)
    reg.register("const", Constant)
    assert reg.create("const").score(None) == 1.0
    assert reg.create("const", value=0.25).score(None) == 0.25
    assert "const" in reg and "nope" not in reg


def test_register_as_decorator():
    reg = MetricRegistry(entry_point_group=None)

    @reg.register("deco")
    class Deco(Constant):
        pass

    assert isinstance(reg.create("deco"), Deco)


def test_duplicate_names_need_overwrite():
    reg = MetricRegistry(entry_point_group=None)
    reg.register("m", Constant)
    with pytest.raises(ValueError, match="already registered"):
        reg.register("m", Constant)
    reg.register("m", lambda: Constant(0.5), overwrite=True)
    assert reg.create("m").score(None) == 0.5


@pytest.mark.parametrize("bad", ["", "has space", "dot.ted", "slash/x"])
def test_invalid_names_rejected(bad):
    with pytest.raises(ValueError, match="invalid metric name"):
        MetricRegistry(entry_point_group=None).register(bad, Constant)


def test_non_callable_and_non_metric_factories_rejected():
    reg = MetricRegistry(entry_point_group=None)
    with pytest.raises(TypeError, match="must be callable"):
        reg.register("x", 42)
    reg.register("y", lambda: "not a metric")
    with pytest.raises(TypeError, match="not a Metric"):
        reg.create("y")


def test_unknown_metric_lists_what_exists():
    reg = MetricRegistry(entry_point_group=None)
    reg.register("a_metric", Constant)
    with pytest.raises(UnknownMetricError) as exc:
        reg.create("b_metric")
    assert "a_metric" in str(exc.value)
    assert isinstance(exc.value, KeyError)  # still a KeyError for callers that catch that


def test_plugins_load_lazily_and_once(monkeypatch):
    calls = patch_entry_points(monkeypatch, [FakeEntryPoint("plug", Constant)])
    reg = MetricRegistry()
    reg.register("local", Constant)
    reg.create("local")
    assert calls == []  # a known name never touches entry points
    assert isinstance(reg.create("plug"), Constant)
    reg.names()
    assert calls == ["llmeval.metrics"]


def test_broken_plugin_is_logged_not_raised(monkeypatch, caplog):
    patch_entry_points(monkeypatch, [
        FakeEntryPoint("broken", error=ImportError("no module named fancy")),
        FakeEntryPoint("good", Constant),
    ])
    reg = MetricRegistry()
    with caplog.at_level(logging.WARNING):
        names = reg.names()
    assert "good" in names and "broken" not in names
    assert "could not load plugin metric 'broken'" in caplog.text


def test_plugin_cannot_shadow_builtin(monkeypatch, caplog):
    patch_entry_points(monkeypatch, [FakeEntryPoint("m", lambda: Constant(0.0))])
    reg = MetricRegistry()
    reg.register("m", Constant)
    with caplog.at_level(logging.WARNING):
        reg.names()
    assert reg.create("m").score(None) == 1.0
    assert "already registered" in caplog.text


def test_function_metric_wraps_plain_callable():
    m = FunctionMetric("len_match", lambda p, refs: float(len(p) == len(refs[0])))
    assert m.name == "len_match"
    assert m.requires == {Requirement.REFERENCES}
    assert m.score(MetricInput(sample_id="1", input="", prediction="ab", references=("xy",))) == 1.0


@pytest.mark.parametrize("value", [0, 0.0, 0.5, 1, 1.0])
def test_check_score_accepts_unit_interval(value):
    assert check_score("m", "s", value) == float(value)


@pytest.mark.parametrize("value", [float("nan"), 1.0001, -0.1, float("inf"), "0.5", None, True])
def test_check_score_rejects_bad_values(value):
    with pytest.raises(MetricError, match=r"m returned"):
        check_score("m", "s1", value)


def test_check_requirements_reports_every_problem():
    class NeedsContext(Constant):
        requires = frozenset({Requirement.CONTEXT, Requirement.REFERENCES})

    samples = [Sample(id=str(i), input="q") for i in range(7)] + [
        Sample(id="ok", input="q", references=["a"], context=["c"])
    ]
    with pytest.raises(MetricRequirementError) as exc:
        check_requirements({"rag": NeedsContext()}, samples)
    msg = str(exc.value)
    assert "rag needs context, missing for 7 sample(s)" in msg
    assert "rag needs references" in msg
    assert "and 2 more" in msg
    check_requirements({"const": Constant()}, samples)  # needs nothing: passes
