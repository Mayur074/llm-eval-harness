"""Position bias from single-order judge data where the order was randomized.

`PairwiseJudge(order="both")` measures position bias directly by asking twice.
Many existing judge datasets (AlpacaEval, for one) asked once per item with the
order chosen at random. That is a randomized experiment: the "shown first"
label is a coin flip, so it is independent of answer quality, and any
difference in how often an answer wins when it is shown first versus second is
caused by the position (and by anything tied to it, such as the label the
prompt gives each slot).

`order_effect` estimates that difference. For a target answer (the model under
test, say) with score s in [0, 1] (the judge's probability, or its 0/1/0.5
verdict, that the target wins):

    effect = mean(s | target shown first) - mean(s | target shown second)

Positive means the judge favours whichever answer it reads first. With
`strata` (one per model, for example) the effect is computed inside each
stratum and averaged with weights proportional to stratum size, so a stratum
that happened to get more "first" coin flips cannot move the estimate through
its overall win rate.

`clusters` names the unit that was randomized. If one coin flip set the order
for a whole group of rows (AlpacaEval flips once per instruction and reuses the
result for every model), the rows of a group are not independent experiments
and treating them as such makes the p-value and CI far too optimistic. With
clusters the randomization test re-flips whole clusters and the bootstrap
resamples whole clusters. Clusters are re-randomized within a stratum when each
cluster lies inside one stratum, and across all strata otherwise.

Inference follows the design: the p-value is a randomization test (exact up to
Monte Carlo error, no distributional assumption) that keeps the number of
"first" units in each block fixed; the CI is a percentile bootstrap that
resamples "first" and "second" units separately.

`first_rate` is the share of the win that went to whichever answer was shown
first, averaged over rows. With balanced randomization it is about
0.5 + effect / 2 regardless of how good the target is.
"""

from __future__ import annotations

import logging

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict

from ..stats.bootstrap import Interval, Seed, _rng

log = logging.getLogger(__name__)

# Permutation and bootstrap weights are (chunk, units) matrices; keep each near 16 MB of float64.
_CHUNK_ELEMENTS = 2_000_000


class OrderEffect(BaseModel):
    """Effect of showing the target answer first, from randomized single-order judgments."""

    model_config = ConfigDict(frozen=True)

    effect: float  # mean(s | first) - mean(s | second), stratum-weighted
    ci: Interval
    p_value: float  # two-sided randomization test
    n: int  # rows used (in strata that had both orders)
    n_first: int
    n_units: int  # randomized units: clusters, or rows without clusters
    n_strata: int
    n_strata_skipped: int  # strata with only one order, which carry no information about position
    mean_when_first: float
    mean_when_second: float
    first_rate: float  # mean share of the win that went to the answer shown first
    n_permutations: int


def _codes(labels: np.ndarray) -> tuple[np.ndarray, int]:
    _, codes = np.unique(labels, return_inverse=True)
    return codes.ravel(), int(codes.max()) + 1 if codes.size else 0


def _effects(first_w: np.ndarray, second_w: np.ndarray, sums: np.ndarray, counts: np.ndarray,
             weights: np.ndarray) -> np.ndarray:
    """Stratum-weighted mean difference for each row of unit weights (B, G); NaN if a stratum loses an arm."""
    with np.errstate(invalid="ignore", divide="ignore"):
        m1 = (first_w @ sums.T) / (first_w @ counts.T)
        m0 = (second_w @ sums.T) / (second_w @ counts.T)
    return (m1 - m0) @ weights


def _chunks(total: int, units: int) -> list[tuple[int, int]]:
    size = max(1, _CHUNK_ELEMENTS // max(units, 1))
    return [(start, min(size, total - start)) for start in range(0, total, size)]


def order_effect(scores: ArrayLike, shown_first: ArrayLike, *, strata: ArrayLike | None = None,
                 clusters: ArrayLike | None = None, n_permutations: int = 5_000, n_resamples: int = 2_000,
                 confidence: float = 0.95, seed: Seed = 0) -> OrderEffect:
    """Estimate position bias from judgments where the display order was randomized.

    `scores[i]` is the target's score on row i (in the caller's terms, not the
    display order) and `shown_first[i]` whether the target was displayed first.
    `clusters[i]` is the randomization unit of row i; the order must be the same
    for every row of a cluster. Only valid when the order was actually
    randomized independently of the items; on hand-picked orders the estimate
    mixes position with quality.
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
    stratum_labels = np.zeros(s.size, dtype=int) if strata is None else np.asarray(strata)
    if stratum_labels.shape != s.shape:
        raise ValueError(f"strata must have one label per score, got shape {stratum_labels.shape}")
    cluster_labels = np.arange(s.size) if clusters is None else np.asarray(clusters)
    if cluster_labels.shape != s.shape:
        raise ValueError(f"clusters must have one label per score, got shape {cluster_labels.shape}")

    k_codes, n_strata_all = _codes(stratum_labels)
    g_codes, n_units = _codes(cluster_labels)
    unit_first = np.zeros(n_units, dtype=bool)
    unit_first[g_codes[first]] = True
    if np.any(unit_first[g_codes] != first):
        raise ValueError("shown_first varies within a cluster; clusters must be the units the order was drawn for")

    sums = np.zeros((n_strata_all, n_units))
    counts = np.zeros((n_strata_all, n_units))
    np.add.at(sums, (k_codes, g_codes), s)
    np.add.at(counts, (k_codes, g_codes), 1.0)
    usable = (counts[:, unit_first].sum(axis=1) > 0) & (counts[:, ~unit_first].sum(axis=1) > 0)
    skipped = int(n_strata_all - usable.sum())
    if not usable.any():
        raise ValueError("no stratum has items shown in both orders; position bias is not estimable")
    if skipped:
        log.warning("%d strata had items in only one order and were left out", skipped)
    sums, counts = sums[usable], counts[usable]
    keep_units = counts.sum(axis=0) > 0
    sums, counts, unit_first = sums[:, keep_units], counts[:, keep_units], unit_first[keep_units]
    n_units = int(keep_units.sum())
    weights = counts.sum(axis=1) / counts.sum()
    z = unit_first.astype(float)
    effect = float(_effects(z[None], 1.0 - z[None], sums, counts, weights)[0])

    # Blocks for re-randomization: strata when clusters are nested in them, else everything together.
    unit_stratum = np.argmax(counts > 0, axis=0)
    nested = bool(np.all((counts > 0).sum(axis=0) == 1))
    block_of_unit = unit_stratum if nested else np.zeros(n_units, dtype=int)
    blocks = [np.flatnonzero(block_of_unit == b) for b in np.unique(block_of_unit)]

    rng = _rng(seed)
    perm = np.empty(n_permutations)
    for start, b_count in _chunks(n_permutations, n_units):
        w1 = np.zeros((b_count, n_units))
        for units in blocks:
            m = int(unit_first[units].sum())
            if m in (0, units.size):
                w1[:, units] = unit_first[units]
                continue
            keys = rng.random((b_count, units.size))
            picked = np.argpartition(keys, m - 1, axis=1)[:, :m]  # a random subset of m units
            w1[np.arange(b_count)[:, None], units[picked]] = 1.0
        perm[start:start + b_count] = _effects(w1, 1.0 - w1, sums, counts, weights)
    valid = perm[np.isfinite(perm)]
    if valid.size < perm.size:
        log.warning("%d of %d re-randomizations left a stratum with one order and were dropped",
                    perm.size - valid.size, perm.size)
    tol = 1e-12 * max(1.0, abs(effect))
    p = float((np.sum(np.abs(valid) >= abs(effect) - tol) + 1) / (valid.size + 1))

    # Bootstrap: resample "first" units and "second" units separately within each block.
    boot = np.empty(n_resamples)
    groups = [g for units in blocks for g in (units[unit_first[units]], units[~unit_first[units]]) if g.size]
    for start, b_count in _chunks(n_resamples, n_units):
        w = np.zeros((b_count, n_units))
        rows = np.arange(b_count)[:, None]
        for g in groups:
            draws = g[rng.integers(0, g.size, (b_count, g.size))]
            np.add.at(w, (np.broadcast_to(rows, draws.shape), draws), 1.0)
        w1 = w * unit_first
        boot[start:start + b_count] = _effects(w1, w - w1, sums, counts, weights)
    boot = boot[np.isfinite(boot)]
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(boot, [alpha, 1.0 - alpha])
    ci = Interval(estimate=effect, low=float(low), high=float(high), confidence=confidence,
                  method="percentile", n_units=n_units, n_resamples=int(boot.size),
                  n_invalid=n_resamples - int(boot.size))

    s1, c1 = float(sums[:, unit_first].sum()), float(counts[:, unit_first].sum())
    s0, c0 = float(sums[:, ~unit_first].sum()), float(counts[:, ~unit_first].sum())
    return OrderEffect(effect=effect, ci=ci, p_value=p, n=int(c1 + c0), n_first=int(c1), n_units=n_units,
                       n_strata=int(usable.sum()), n_strata_skipped=skipped,
                       mean_when_first=s1 / c1, mean_when_second=s0 / c0,
                       first_rate=(s1 + (c0 - s0)) / (c1 + c0), n_permutations=n_permutations)
