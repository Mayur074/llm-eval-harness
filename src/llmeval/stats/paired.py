"""Paired comparison of two systems scored on the same samples.

When A and B answer the same questions, the per-question difference is what
matters: hard questions are hard for both, and pairing removes that shared
variance. Comparing two independent CIs throws it away and is much less sensitive.

`paired_permutation_test` is the sign-flip test: under the null hypothesis that
A and B are exchangeable, each difference is equally likely to have either sign.
It makes no normality assumption, works for bounded and discrete scores, and is
exact for up to `exact_max_nonzero` non-zero differences. For 0/1 scores (exact
match) it is the same as the exact McNemar test, which the tests check.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict

from .bootstrap import Interval, Method, Seed, _rng, bootstrap_ci

Alternative = Literal["two-sided", "greater", "less"]

# 2**16 sign patterns is about 1M floats; above that, Monte Carlo.
EXACT_MAX_NONZERO = 16
# Hard cap on the exact enumeration: 2**20 patterns x 20 columns is already 160 MB.
_EXACT_LIMIT = 20
_CHUNK_ELEMENTS = 1_000_000


class SignificanceResult(BaseModel):
    """Outcome of a hypothesis test."""

    model_config = ConfigDict(frozen=True)

    test: str
    statistic: float  # mean difference (B - A) for the permutation test, the test statistic otherwise
    p_value: float
    n: int
    alternative: Alternative
    method: str  # "exact", "monte_carlo", "normal", "t"
    n_resamples: int | None = None


def paired_differences(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """b - a per sample, after checking both are 1-D, non-empty, the same length and finite."""
    xa, xb = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if xa.ndim != 1 or xa.shape != xb.shape:
        raise ValueError(f"a and b must be 1-D and the same length, got {xa.shape} and {xb.shape}")
    if xa.size == 0:
        raise ValueError("no paired samples")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(xb))):
        raise ValueError("scores contain NaN or inf")
    return xb - xa


def _extreme(t: np.ndarray, observed: float, alternative: Alternative, tol: float) -> np.ndarray:
    # The tolerance makes the observed sign pattern count as "at least as extreme" as itself despite
    # float rounding in the sums.
    if alternative == "two-sided":
        return np.abs(t) >= abs(observed) - tol
    if alternative == "greater":
        return t >= observed - tol
    return t <= observed + tol


def paired_permutation_test(a: ArrayLike, b: ArrayLike, *, alternative: Alternative = "two-sided",
                            n_resamples: int = 10_000, seed: Seed = 0,
                            exact_max_nonzero: int = EXACT_MAX_NONZERO) -> SignificanceResult:
    """Sign-flip permutation test on the paired differences `b - a`.

    `alternative="greater"` tests whether B scores higher than A. Exact when there are at
    most `exact_max_nonzero` non-zero differences, otherwise Monte Carlo with the
    (count + 1) / (n_resamples + 1) estimate, which never reports p = 0.
    """
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"unknown alternative {alternative!r}")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    if not 0 <= exact_max_nonzero <= _EXACT_LIMIT:
        raise ValueError(f"exact_max_nonzero must be between 0 and {_EXACT_LIMIT}, got {exact_max_nonzero}")
    d = paired_differences(a, b)
    n = d.size
    observed_mean = float(d.mean())
    nonzero = d[d != 0.0]
    m = nonzero.size
    if m == 0:
        return SignificanceResult(test="paired_permutation", statistic=0.0, p_value=1.0, n=n,
                                  alternative=alternative, method="exact")
    observed = float(nonzero.sum())
    magnitude = np.abs(nonzero)
    tol = 1e-9 * max(1.0, float(magnitude.sum()))

    if m <= exact_max_nonzero:
        patterns = np.arange(2**m, dtype=np.int64)[:, None] >> np.arange(m)
        signs = (patterns & 1) * 2.0 - 1.0
        p = float(np.mean(_extreme(signs @ magnitude, observed, alternative, tol)))
        return SignificanceResult(test="paired_permutation", statistic=observed_mean, p_value=p, n=n,
                                  alternative=alternative, method="exact")

    rng = _rng(seed)
    hits = 0
    chunk = max(1, _CHUNK_ELEMENTS // m)
    for start in range(0, n_resamples, chunk):
        k = min(chunk, n_resamples - start)
        signs = rng.integers(0, 2, size=(k, m)) * 2.0 - 1.0
        hits += int(np.sum(_extreme(signs @ magnitude, observed, alternative, tol)))
    p = (hits + 1) / (n_resamples + 1)
    return SignificanceResult(test="paired_permutation", statistic=observed_mean, p_value=p, n=n,
                              alternative=alternative, method="monte_carlo", n_resamples=n_resamples)


def paired_bootstrap_ci(a: ArrayLike, b: ArrayLike, *, clusters: ArrayLike | None = None,
                        confidence: float = 0.95, n_resamples: int = 2000, method: Method = "bca",
                        seed: Seed = 0) -> Interval:
    """Confidence interval for the mean difference `b - a`, resampling pairs together."""
    return bootstrap_ci(paired_differences(a, b), clusters=clusters, confidence=confidence,
                        n_resamples=n_resamples, method=method, seed=seed)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values, in the input order.

    Controls the family-wise error rate when several metrics are tested on the same pair of
    runs. Uniformly more powerful than plain Bonferroni, and needs no independence assumption.
    """
    p = np.asarray(p_values, dtype=float)
    if p.size == 0:
        return []
    if np.any((p < 0) | (p > 1)) or not np.all(np.isfinite(p)):
        raise ValueError("p-values must be in [0, 1]")
    order = np.argsort(p, kind="stable")
    m = p.size
    scaled = np.minimum(1.0, (m - np.arange(m)) * p[order])
    adjusted = np.maximum.accumulate(scaled)
    out = np.empty(m)
    out[order] = adjusted
    return out.tolist()
