"""ROUGE-N and ROUGE-L F-measure (Lin, 2004), matching Google's rouge-score package.

Tokenization follows rouge-score's default: lowercase, replace anything that
is not [a-z0-9] with a space, split on whitespace. No stemming by default
(rouge-score's `use_stemmer=False`); Porter stemming is left out to avoid a
heavy dependency for a small gain on short answers.

With several references the score is the best F-measure over references,
the same as `RougeScorer.score_multi`.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

from .base import Metric, MetricInput

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def rouge_tokenize(text: str) -> list[str]:
    return _NON_ALNUM.sub(" ", text.lower()).split()


def _f_measure(overlap: int, pred_len: int, ref_len: int) -> float:
    if overlap == 0 or pred_len == 0 or ref_len == 0:
        return 0.0
    precision = overlap / pred_len
    recall = overlap / ref_len
    return 2 * precision * recall / (precision + recall)


def lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    """Longest common subsequence length, O(len(a) * len(b)) time, O(min) memory."""
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            curr[j] = prev[j - 1] + 1 if x == y else max(prev[j], curr[j - 1])
        prev = curr
    return prev[-1]


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F-measure from the longest common subsequence of tokens."""
    pred, ref = rouge_tokenize(prediction), rouge_tokenize(reference)
    return _f_measure(lcs_length(pred, ref), len(pred), len(ref))


def rouge_n(prediction: str, reference: str, n: int) -> float:
    """ROUGE-N F-measure from clipped n-gram overlap."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    pred, ref = rouge_tokenize(prediction), rouge_tokenize(reference)
    pred_grams = Counter(tuple(pred[i:i + n]) for i in range(len(pred) - n + 1))
    ref_grams = Counter(tuple(ref[i:i + n]) for i in range(len(ref) - n + 1))
    overlap = sum((pred_grams & ref_grams).values())
    return _f_measure(overlap, sum(pred_grams.values()), sum(ref_grams.values()))


class RougeLMetric(Metric):
    """ROUGE-L F-measure, best over the references."""

    name = "rouge_l"

    def score(self, item: MetricInput) -> float:
        return max(rouge_l(item.prediction, ref) for ref in item.references)


class RougeNMetric(Metric):
    """ROUGE-N F-measure for a given n, best over the references."""

    def __init__(self, n: int = 1) -> None:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        self.n = n
        self.name = f"rouge_{n}"  # type: ignore[misc]

    def score(self, item: MetricInput) -> float:
        return max(rouge_n(item.prediction, ref, self.n) for ref in item.references)
