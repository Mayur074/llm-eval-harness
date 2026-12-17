"""llmeval: a small, modular evaluation harness for LLM applications."""

from .compare import Comparison, compare_runs
from .config import RunConfig, load_config
from .datasets import load_dataset
from .experiment import RunRecord, run_from_config
from .runner import run_eval
from .store import load_run, save_run
from .types import Prediction, RunResult, Sample, SampleResult

__version__ = "0.1.0"

__all__ = [
    "Comparison",
    "Prediction",
    "RunConfig",
    "RunRecord",
    "RunResult",
    "Sample",
    "SampleResult",
    "compare_runs",
    "load_config",
    "load_dataset",
    "load_run",
    "run_eval",
    "run_from_config",
    "save_run",
]
