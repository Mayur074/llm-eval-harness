"""Metrics take (prediction, references) and return a float in [0, 1]."""

from __future__ import annotations

from collections.abc import Callable

from .text import best_over_references, exact_match, normalize, token_f1

MetricFn = Callable[[str, list[str]], float]


def em(prediction: str, references: list[str]) -> float:
    return best_over_references(exact_match, prediction, references)


def f1(prediction: str, references: list[str]) -> float:
    return best_over_references(token_f1, prediction, references)


# A proper registry with plugins comes on day 3; this is enough for now.
METRICS: dict[str, MetricFn] = {"exact_match": em, "f1": f1}

__all__ = ["METRICS", "MetricFn", "em", "exact_match", "f1", "normalize", "token_f1"]
