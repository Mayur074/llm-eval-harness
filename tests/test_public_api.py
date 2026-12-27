"""The public API that other projects import (multi-agent-system, llm-finetuning-lab).

These tests fail when a name they rely on is renamed or removed, so a breaking
change shows up here first instead of in another repository's CI.
"""

import importlib
import importlib.resources
import inspect
from importlib.metadata import version

import pytest

import llmeval

PUBLIC_MODULES = ["llmeval", "llmeval.metrics", "llmeval.models", "llmeval.judges", "llmeval.rag",
                  "llmeval.stats", "llmeval.report"]

# What the downstream projects use. Adding names is fine; removing or renaming one is a breaking change.
STABLE = {
    "llmeval": ["Sample", "Prediction", "RunResult", "RunRecord", "load_dataset", "load_predictions", "run_eval",
                "arun_eval", "score_outputs", "score_from_config", "run_from_config", "load_config", "save_run",
                "load_run", "compare_runs", "gate_runs", "gate_scores", "load_policy"],
    "llmeval.metrics": ["Metric", "MetricInput", "register_metric", "get_metric", "list_metrics", "exact_match",
                        "token_f1"],
    "llmeval.models": ["ModelClient", "GenerationParams", "Completion", "MockClient", "make_client"],
    "llmeval.judges": ["PointwiseJudge", "PairwiseJudge", "Rubric", "get_rubric", "cohen_kappa", "order_effect"],
    "llmeval.rag": ["FaithfulnessMetric", "ContextRecallMetric", "ContextPrecisionMetric", "AnswerRelevanceMetric"],
    "llmeval.stats": ["Interval", "bootstrap_ci", "bootstrap_stat", "wilson_ci", "paired_permutation_test",
                      "paired_bootstrap_ci", "holm_adjust", "minimum_detectable_effect", "resampled_power",
                      "diebold_mariano", "meta_correlation", "fixed_effects_slope"],
    "llmeval.report": ["build_report", "render_html"],
}


@pytest.mark.parametrize("module_name", PUBLIC_MODULES)
def test_every_exported_name_exists_and_all_is_sorted(module_name):
    module = importlib.import_module(module_name)
    missing = [name for name in module.__all__ if not hasattr(module, name)]
    assert missing == []
    assert list(module.__all__) == sorted(module.__all__)
    assert len(set(module.__all__)) == len(module.__all__)


@pytest.mark.parametrize(("module_name", "names"), STABLE.items())
def test_stable_names_are_exported(module_name, names):
    module = importlib.import_module(module_name)
    assert [n for n in names if n not in module.__all__] == []


@pytest.mark.parametrize("module_name", PUBLIC_MODULES)
def test_public_functions_have_docstrings_and_annotations(module_name):
    module = importlib.import_module(module_name)
    for name in module.__all__:
        obj = getattr(module, name)
        if not inspect.isfunction(obj):
            continue
        assert inspect.getdoc(obj), f"{module_name}.{name} has no docstring"
        sig = inspect.signature(obj)
        assert sig.return_annotation is not inspect.Signature.empty, f"{module_name}.{name} has no return type"


@pytest.mark.parametrize("module_name", PUBLIC_MODULES)
def test_public_classes_have_their_own_docstring(module_name):
    module = importlib.import_module(module_name)
    # pydantic models inherit BaseModel's long docstring, so look at the class's own __doc__
    # only classes defined in llmeval: on Python 3.10 a typing alias such as MetricFn counts as a class
    classes = {name: getattr(module, name) for name in module.__all__}
    undocumented = [name for name, obj in classes.items()
                    if inspect.isclass(obj) and getattr(obj, "__module__", "").startswith("llmeval")
                    and not obj.__dict__.get("__doc__")]
    assert undocumented == []


def test_version_matches_the_installed_package():
    assert llmeval.__version__ == version("llmeval")


def test_package_is_marked_as_typed():
    assert importlib.resources.files("llmeval").joinpath("py.typed").is_file()
