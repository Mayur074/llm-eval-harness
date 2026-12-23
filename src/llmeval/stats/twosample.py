"""Unpaired comparison of two groups of scores (a slice against the rest of a run).

`paired_permutation_test` needs the same samples scored twice. A slice of one run
("questions tagged multi-hop") against the remaining samples is a different
design: two disjoint groups, so the test permutes group labels instead of signs.
Under the null hypothesis that the label carries no information, every way of
splitting the pooled scores into groups of the observed sizes is equally likely.

Exact enumeration is used while the number of splits is small, Monte Carlo
otherwise, with the (count + 1) / (B + 1) estimate so a p-value is never 0.
"""

from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
from numpy.typing import ArrayLike

from .bootstrap import Seed, _rng
from .paired import Alternative, SignificanceResult

# Up to this many label splits, enumerate them all (C(20, 10) = 184,756).
EXACT_MAX_SPLITS = 200_000
# Monte Carlo draws are done in chunks of about this many floats.
_CHUNK_ELEMENTS = 1_000_000


def two_sample_permutation_test(
    x: ArrayLike,
    y: ArrayLike,
    *,
    alternative: Alternative = "two-sided",
    n_resamples: int = 10_000,
    seed: Seed = 0,
    exact_max_splits: int = EXACT_MAX_SPLITS,
) -> SignificanceResult:
    """Permutation test for mean(x) - mean(y) with x and y independent groups.

    "greater" tests whether x scores higher than y. Returns the observed
    difference of means and the p-value; `method` is "exact" or "monte_carlo".
    """
    a = np.asarray(x, dtype=float).ravel()
    b = np.asarray(y, dtype=float).ravel()
    if a.size < 1 or b.size < 1:
        raise ValueError(f"need at least one score in each group, got {a.size} and {b.size}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("scores must be finite")
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"unknown alternative {alternative!r}")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")

    pooled = np.concatenate([a, b])
    n, k = pooled.size, a.size
    total = pooled.sum()
    observed = float(a.mean() - b.mean())
    if np.ptp(pooled) == 0.0:  # every score equal: no split can differ
        return _result(observed, 1.0, n, alternative, "exact", None)

    def diffs(group_sums: np.ndarray) -> np.ndarray:
        return group_sums / k - (total - group_sums) / (n - k)

    n_splits = comb(n, k)
    if n_splits <= exact_max_splits:
        sums = np.fromiter((pooled[list(idx)].sum() for idx in combinations(range(n), k)), dtype=float,
                           count=n_splits)
        stats = diffs(sums)
        p = _tail_share(stats, observed, alternative, plus_one=False)
        return _result(observed, p, n, alternative, "exact", None)

    rng = _rng(seed)
    chunk = max(1, _CHUNK_ELEMENTS // n)
    stats_parts = []
    done = 0
    while done < n_resamples:
        m = min(chunk, n_resamples - done)
        # m independent shuffles of the pooled scores; the first k of each go to group x
        shuffled = rng.permuted(np.broadcast_to(pooled, (m, n)), axis=1)
        stats_parts.append(diffs(shuffled[:, :k].sum(axis=1)))
        done += m
    stats = np.concatenate(stats_parts)
    p = _tail_share(stats, observed, alternative, plus_one=True)
    return _result(observed, p, n, alternative, "monte_carlo", n_resamples)


def _result(observed: float, p: float, n: int, alternative: Alternative, method: str,
            n_resamples: int | None) -> SignificanceResult:
    return SignificanceResult(test="two_sample_permutation", statistic=observed, p_value=p, n=n,
                              alternative=alternative, method=method, n_resamples=n_resamples)


def _tail_share(stats: np.ndarray, observed: float, alternative: Alternative, *, plus_one: bool) -> float:
    # A small tolerance so floating point noise in the sums doesn't push the observed split out of its own tail.
    tol = 1e-9 * max(1.0, abs(observed))
    if alternative == "greater":
        hits = np.count_nonzero(stats >= observed - tol)
    elif alternative == "less":
        hits = np.count_nonzero(stats <= observed + tol)
    else:
        hits = np.count_nonzero(np.abs(stats) >= abs(observed) - tol)
    if plus_one:
        return float((hits + 1) / (stats.size + 1))
    return float(min(1.0, hits / stats.size))
