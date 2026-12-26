"""Position bias from single-order judge data where the order was randomized.

`PairwiseJudge(order="both")` measures position bias directly by asking twice.
Many existing judge datasets (AlpacaEval, for one) asked once per item with the
order chosen at random. That is a randomized experiment: each item's
"shown first" label is a coin flip, so it is independent of answer quality,
and any difference in how often an answer wins when it is shown first versus
second is caused by the position.

`order_effect` estimates that difference. For a target answer (the model under
test, say) with score s in [0, 1] (the judge's probability, or its 0/1/0.5
verdict, that the target wins):

    effect = mean(s | target shown first) - mean(s | target shown second)

Positive means the judge favours whichever answer it reads first. With
`strata` (one per model, for example) the effect is computed inside each
stratum and averaged with weights proportional to stratum size, so a stratum
that happened to get more "first" coin flips cannot move the estimate through
its overall win rate.

Inference follows the design. The p-value comes from re-randomizing the order
labels within each stratum (a randomization test, exact up to Monte Carlo
error, with no distributional assumption). The confidence interval comes from
a bootstrap that resamples within each (stratum, order) cell.

`first_rate` is the share of the win that went to whichever answer was shown
first, averaged over items. With balanced randomization it is 0.5 + effect / 2
regardless of how good the target is.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict

from ..stats.bootstrap import Interval, Seed, _rng

log = logging.getLogger(__name__)

_CHUNK_ELEMENTS = 2_000_000


class OrderEffect(BaseModel):
    """Effect of showing the target answer first, from randomized single-order judgments."""

    model_config = ConfigDict(frozen=True)

    effect: float  # mean(s | first) - mean(s | second), stratum-weighted
    ci: Interval
    p_value: float  # two-sided randomization test
    n: int  # items used (in strata that had both orders)
    n_first: int
    n_strata: int
    n_strata_skipped: int  # strata with only one order, which carry no information about position
    mean_when_first: float
    mean_when_second: float
    first_rate: float  # mean share of the win that went to the answer shown first
    n_permutations: int


def _strata_cells(s: np.ndarray, first: np.ndarray,
                  strata: np.ndarray) -> tuple[list[tuple[np.ndarray, np.ndarray]], int]:
    cells: list[tuple[np.ndarray, np.ndarray]] = []
    skipped = 0
    for label in np.unique(strata):
        m = strata == label
        f, sv = first[m], s[m]
        if f.all() or not f.any():
            skipped += 1
            continue
        cells.append((sv[f], sv[~f]))
    return cells, skipped


def _weighted_effect(cells: list[tuple[np.ndarray, np.ndarray]]) -> float:
    total = sum(a.size + b.size for a, b in cells)
    return sum((a.size + b.size) / total * (a.mean() - b.mean()) for a, b in cells)


def order_effect(scores: ArrayLike, shown_first: ArrayLike, *, strata: ArrayLike | None = None,
                 n_permutations: int = 5_000, n_resamples: int = 2_000, confidence: float = 0.95,
                 seed: Seed = 0) -> OrderEffect:
    """Estimate position bias from judgments where the display order was randomized per item.

    `scores[i]` is the target's score on item i (in the caller's terms, not the
    display order) and `shown_first[i]` whether the target was displayed first.
    Only valid when the order was actually randomized independently of the
    items; on hand-picked orders the estimate mixes position with quality.
    """
    s = np.asarray(scores, dtype=float)
    first = np.asarray(shown_first)
    if s.ndim != 1 or first.shape != s.shape:
        raise ValueError(f"scores and shown_first must be 1-D and the same length, got {s.shape} and {first.shape}")
    if first.dtype != bool:
        if not np.isin(first, (0, 1)).all():
            raise ValueError("shown_first must be boolean (or 0/1)")
        first = first.astype(bool)
    if not np.all(np.isfinite(s)) or (s.size and (s.min() < 0.0 or s.max() > 1.0)):
        raise ValueError("scores must be finite and in [0, 1]")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_permutations < 1 or n_resamples < 1:
        raise ValueError("n_permutations and n_resamples must be positive")
    labels = np.zeros(s.size, dtype=int) if strata is None else np.asarray(strata)
    if labels.shape != s.shape:
        raise ValueError(f"strata must have one label per score, got shape {labels.shape}")
    cells, skipped = _strata_cells(s, first, labels)
    if not cells:
        raise ValueError("no stratum has items shown in both orders; position bias is not estimable")
    if skipped:
        log.warning("%d strata had items in only one order and were left out", skipped)
    rng = _rng(seed)
    effect = _weighted_effect(cells)
    n = sum(a.size + b.size for a, b in cells)
    weights = [(a.size + b.size) / n for a, b in cells]

    # Randomization test: within each stratum, every split of its scores into groups of the observed
    # sizes was equally likely under "position has no effect". Drawn in chunks to bound memory.
    perm = np.zeros(n_permutations)
    largest = max(a.size + b.size for a, b in cells)
    chunk = max(1, _CHUNK_ELEMENTS // largest)
    for start in range(0, n_permutations, chunk):
        b_count = min(chunk, n_permutations - start)
        acc = np.zeros(b_count)
        for w, (a, b) in zip(weights, cells, strict=True):
            pooled = np.concatenate([a, b])
            keys = rng.random((b_count, pooled.size))
            picked = np.argpartition(keys, a.size - 1, axis=1)[:, : a.size]  # a random subset of size |a|
            sum_first = pooled[picked].sum(axis=1)
            acc += w * (sum_first / a.size - (pooled.sum() - sum_first) / b.size)
        perm[start:start + b_count] = acc
    tol = 1e-12 * max(1.0, abs(effect))
    p = float((np.sum(np.abs(perm) >= abs(effect) - tol) + 1) / (n_permutations + 1))

    # Stratified bootstrap: resample each (stratum, order) cell on its own, keeping the cell sizes.
    boot = np.zeros(n_resamples)
    for w, (a, b) in zip(weights, cells, strict=True):
        ma = a[rng.integers(0, a.size, (n_resamples, a.size))].mean(axis=1)
        mb = b[rng.integers(0, b.size, (n_resamples, b.size))].mean(axis=1)
        boot += w * (ma - mb)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(boot, [alpha, 1.0 - alpha])
    ci = Interval(estimate=effect, low=float(low), high=float(high), confidence=confidence,
                  method="percentile", n_units=n, n_resamples=n_resamples)

    in_first = np.concatenate([a for a, _ in cells])
    in_second = np.concatenate([b for _, b in cells])
    first_share = np.concatenate([in_first, 1.0 - in_second])
    return OrderEffect(effect=float(effect), ci=ci, p_value=p, n=n, n_first=int(in_first.size),
                       n_strata=len(cells), n_strata_skipped=skipped,
                       mean_when_first=float(in_first.mean()), mean_when_second=float(in_second.mean()),
                       first_rate=float(first_share.mean()), n_permutations=n_permutations)
