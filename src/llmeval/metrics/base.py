"""The Metric interface.

A metric scores one model output at a time and returns a float in [0, 1],
higher is better. Metrics declare which sample fields they need
(`requires`), so the runner can reject a bad config before it calls a
model and spends money. Metrics that are cheaper in bulk (embedding
similarity, LLM judges) override `score_batch`. A metric can also return
per-item details (`score_batch_with_details`), which is how judge
rationales reach the saved run.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from enum import Enum
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict


class Requirement(str, Enum):
    """Sample fields a metric reads. Checked before any model call."""

    REFERENCES = "references"
    CONTEXT = "context"


class MetricInput(BaseModel):
    """Everything a metric may look at for one sample."""

    model_config = ConfigDict(frozen=True)

    sample_id: str
    input: str
    prediction: str
    references: tuple[str, ...] = ()
    context: tuple[str, ...] = ()


class MetricError(Exception):
    """A metric failed or returned an invalid score."""


class MetricRequirementError(ValueError):
    """Samples are missing fields that a requested metric needs."""


class Metric(ABC):
    """Base class for all metrics.

    Subclasses set `name` and `requires`, and implement `score`. The instance
    attribute `name` defaults to the class one, so two configured copies of a
    metric (say, two embedding models) can be told apart in results.
    """

    name: ClassVar[str] = "metric"
    requires: ClassVar[frozenset[Requirement]] = frozenset({Requirement.REFERENCES})

    @abstractmethod
    def score(self, item: MetricInput) -> float: ...

    def score_batch(self, items: Sequence[MetricInput]) -> list[float]:
        """Score many items. Override when batching is cheaper (embeddings, judges)."""
        return [self.score(item) for item in items]

    def score_batch_with_details(
        self, items: Sequence[MetricInput]
    ) -> tuple[list[float], list[dict[str, Any] | None]]:
        """Scores plus optional per-item details (a judge's rationale and raw score, say).

        The runner calls this one, and saves non-empty details next to each
        sample's scores. Metrics with nothing to explain keep the default.
        """
        return self.score_batch(items), [None] * len(items)

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r})"


class FunctionMetric(Metric):
    """Wraps a plain `(prediction, references) -> float` function as a Metric."""

    def __init__(self, name: str, fn: Callable[[str, list[str]], float],
                 requires: Iterable[Requirement] = (Requirement.REFERENCES,)) -> None:
        self.name = name  # type: ignore[misc]  # instance override of the ClassVar default
        self.requires = frozenset(requires)  # type: ignore[misc]
        self._fn = fn

    def score(self, item: MetricInput) -> float:
        return self._fn(item.prediction, list(item.references))


def check_score(metric_name: str, sample_id: str, value: object) -> float:
    """Reject NaN, infinities, non-numbers and values outside [0, 1].

    A plugin metric that returns 1.3 or NaN would silently corrupt every
    average and confidence interval downstream, so fail loudly instead.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MetricError(f"{metric_name} returned {type(value).__name__} for sample {sample_id!r}, expected float")
    value = float(value)
    if math.isnan(value) or not 0.0 <= value <= 1.0:
        raise MetricError(f"{metric_name} returned {value} for sample {sample_id!r}, expected a value in [0, 1]")
    return value


def check_requirements(metrics: Mapping[str, Metric], samples: Sequence[object], max_ids: int = 5) -> None:
    """Raise MetricRequirementError if any sample lacks a field a metric needs.

    `samples` only need `id` plus the attributes named by `Requirement` values.
    All problems are collected into one message so the user fixes them in one go.
    """
    problems: list[str] = []
    for metric_name, metric in metrics.items():
        for req in sorted(metric.requires, key=lambda r: r.value):
            missing = [s.id for s in samples if not getattr(s, req.value)]  # type: ignore[attr-defined]
            if missing:
                shown = ", ".join(repr(m) for m in missing[:max_ids])
                more = f" and {len(missing) - max_ids} more" if len(missing) > max_ids else ""
                problems.append(f"{metric_name} needs {req.value}, missing for {len(missing)} sample(s): {shown}{more}")
    if problems:
        raise MetricRequirementError("; ".join(problems))
