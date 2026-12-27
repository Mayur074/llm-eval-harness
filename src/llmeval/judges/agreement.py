"""Agreement between two raters (judge vs human, judge vs judge).

Raw agreement overstates how good a judge is when one label dominates: if
90% of answers are "correct", a judge that always says "correct" agrees 90%
of the time. Cohen's kappa corrects for the agreement expected by chance
from each rater's label frequencies. For ordinal scores (1 to 5), weighted
kappa gives partial credit to near misses: quadratic weights are the usual
choice and make it close to an intraclass correlation.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from typing import Literal

import numpy as np

Weights = Literal["linear", "quadratic"] | None


def percent_agreement(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Share of items where the two raters gave the same label."""
    _check_pair(a, b)
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def cohen_kappa(a: Sequence[Hashable], b: Sequence[Hashable], *, weights: Weights = None,
                labels: Sequence[Hashable] | None = None) -> float:
    """Cohen's kappa between two raters' labels for the same items.

    `labels` fixes the category set and, for weighted kappa, their order
    (default: the sorted union of observed labels). Weighted kappa needs
    ordered categories, so with `weights` the labels must be sortable or
    given explicitly. Returns NaN when chance disagreement is zero (both
    raters used one and the same label for everything), where kappa is
    undefined.
    """
    _check_pair(a, b)
    if weights not in (None, "linear", "quadratic"):
        raise ValueError(f"weights must be None, 'linear' or 'quadratic', got {weights!r}")
    if labels is None:
        try:
            labels = sorted(set(a) | set(b))  # type: ignore[type-var]
        except TypeError:
            if weights is not None:
                raise ValueError("weighted kappa needs ordered labels; pass labels=[...] in order") from None
            labels = list(dict.fromkeys([*a, *b]))
    index = {lab: i for i, lab in enumerate(labels)}
    if len(index) != len(labels):
        raise ValueError("labels contain duplicates")
    unknown = {x for x in (*a, *b) if x not in index}
    if unknown:
        raise ValueError(f"labels {sorted(map(str, unknown))} are not in the label set")
    k = len(labels)
    if k < 2:
        return math.nan
    observed = np.zeros((k, k))
    for x, y in zip(a, b, strict=True):
        observed[index[x], index[y]] += 1
    observed /= observed.sum()
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0))
    i, j = np.indices((k, k))
    if weights is None:
        w = (i != j).astype(float)
    elif weights == "linear":
        w = np.abs(i - j) / (k - 1)
    else:
        w = ((i - j) / (k - 1)) ** 2
    chance = float((w * expected).sum())
    if chance == 0.0:
        return math.nan
    return 1.0 - float((w * observed).sum()) / chance


def _check_pair(a: Sequence[Hashable], b: Sequence[Hashable]) -> None:
    if len(a) != len(b):
        raise ValueError(f"raters labelled different numbers of items ({len(a)} vs {len(b)})")
    if not a:
        raise ValueError("no items to compare")
