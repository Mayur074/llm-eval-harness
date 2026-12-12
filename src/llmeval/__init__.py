"""llmeval: a small, modular evaluation harness for LLM applications."""

from .datasets import load_dataset
from .runner import run_eval
from .types import Prediction, RunResult, Sample, SampleResult

__version__ = "0.1.0"
__all__ = ["load_dataset", "run_eval", "Sample", "Prediction", "SampleResult", "RunResult"]
