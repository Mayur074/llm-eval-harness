"""llmeval: a small, modular evaluation harness for LLM applications."""

from .compare import Comparison, compare_runs
from .config import RunConfig, load_config
from .datasets import load_dataset
from .experiment import RunRecord, run_from_config, score_from_config
from .gate import GatePolicy, GateResult, gate_runs, gate_scores, load_policy
from .outputs import PredictionsError, load_predictions, score_outputs
from .runner import arun_eval, run_eval
from .store import load_run, save_run
from .types import Prediction, RunResult, Sample, SampleResult
from .usage import Pricing, RunStats

__version__ = "0.1.0"

__all__ = [
    "Comparison",
    "GatePolicy",
    "GateResult",
    "Prediction",
    "PredictionsError",
    "Pricing",
    "RunConfig",
    "RunRecord",
    "RunResult",
    "RunStats",
    "Sample",
    "SampleResult",
    "arun_eval",
    "compare_runs",
    "gate_runs",
    "gate_scores",
    "load_config",
    "load_dataset",
    "load_policy",
    "load_predictions",
    "load_run",
    "run_eval",
    "run_from_config",
    "save_run",
    "score_from_config",
    "score_outputs",
]
