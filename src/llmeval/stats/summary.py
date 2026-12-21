"""Confidence intervals for the aggregate scores of a run."""

from __future__ import annotations

from ..types import RunResult
from .bootstrap import Interval, Method, bootstrap_ci
from .proportion import is_binary, wilson_ci


def metric_intervals(result: RunResult, *, confidence: float = 0.95, n_resamples: int = 2000,
                     method: Method = "bca", seed: int = 0) -> dict[str, Interval]:
    """A confidence interval for every aggregate in `result`, over its samples.

    Metrics whose scores are all 0 or 1 (exact match, pass/fail) get a Wilson interval,
    which stays sensible when every sample has the same score; the rest get a bootstrap
    interval. Failed samples are included with the score they were given (0), the same as
    in `result.aggregates`, so each interval is centred on the reported number. Runs with
    fewer than two samples get no intervals.
    """
    if len(result.samples) < 2:
        return {}
    out = {}
    for name in result.aggregates:
        scores = [s.scores[name] for s in result.samples]
        if is_binary(scores):
            out[name] = wilson_ci(int(sum(scores)), len(scores), confidence=confidence)
        else:
            out[name] = bootstrap_ci(scores, confidence=confidence, n_resamples=n_resamples, method=method,
                                     seed=seed)
    return out
