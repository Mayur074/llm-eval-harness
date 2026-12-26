"""Slope of y on x after absorbing fixed effects, with cluster-robust standard errors.

The question this answers in judge analysis: "holding the model and the prompt
fixed, does a longer answer get a higher judge score?" A raw correlation between
length and score mixes three things: strong models write longer answers, some
prompts call for long answers and are also easier to win, and the judge may
reward length for its own sake. Fixed effects for the model and the prompt
remove the first two (to the extent they are additive), leaving the slope of
score on length within a model and within a prompt.

The fit is ordinary least squares on demeaned data. With two or more factors the
demeaning is done by alternating projections (subtract group means for each
factor in turn until nothing changes), which by the Frisch-Waugh-Lovell theorem
gives the same slope as a regression with one dummy per group, without building
the dummy matrix.

Standard errors are cluster-robust (CR1, the sandwich estimator with a G/(G-1)
correction for G clusters), so rows that share a prompt are not treated as
independent evidence. Inference uses a t distribution with G - 1 degrees of
freedom. Without clusters every row is its own cluster (heteroskedasticity-
robust, HC1-style). The absorbed fixed effects are not counted in the
small-sample correction, which matches the usual practice when the fixed
effects are nested in the clusters, and is slightly anti-conservative when they
are not; with thousands of rows the difference is negligible.

This is a linear probability model when y is a probability. It estimates an
average association, not a causal effect: anything that varies within a model
and within a prompt and moves with x (a model's longer answers being more
thorough, say) is still in the slope.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict

from .distributions import t_ppf, t_sf


class SlopeResult(BaseModel):
    """A fixed-effects slope with its cluster-robust standard error, CI and two-sided p-value."""

    model_config = ConfigDict(frozen=True)

    slope: float
    se: float
    low: float
    high: float
    confidence: float
    p_value: float
    n: int
    n_clusters: int
    n_factors: int
    iterations: int  # alternating-projection sweeps until convergence (1 for a single factor)


def _codes(labels: ArrayLike, n: int, name: str) -> tuple[np.ndarray, int]:
    arr = np.asarray(labels)
    if arr.shape != (n,):
        raise ValueError(f"{name} must be 1-D with one label per row ({n}), got shape {arr.shape}")
    _, codes = np.unique(arr, return_inverse=True)
    return codes.ravel(), int(codes.max()) + 1


def _demean(v: np.ndarray, factors: list[tuple[np.ndarray, int]], *, tol: float,
            max_iter: int) -> tuple[np.ndarray, int]:
    out = v.copy()
    if not factors:
        return out - out.mean(), 1
    counts = [np.bincount(c, minlength=k).astype(float) for c, k in factors]
    scale = max(float(np.abs(v).max()), 1.0)
    for sweep in range(1, max_iter + 1):
        biggest = 0.0
        for (codes, k), cnt in zip(factors, counts, strict=True):
            means = np.bincount(codes, weights=out, minlength=k) / cnt
            biggest = max(biggest, float(np.abs(means).max()))
            out -= means[codes]
        if len(factors) == 1 or biggest <= tol * scale:
            return out, sweep
    raise RuntimeError(f"alternating projections did not converge in {max_iter} sweeps")


def fixed_effects_slope(y: ArrayLike, x: ArrayLike, *, factors: Sequence[ArrayLike] = (),
                        clusters: ArrayLike | None = None, confidence: float = 0.95,
                        tol: float = 1e-10, max_iter: int = 10_000) -> SlopeResult:
    """OLS slope of `y` on `x` with one fixed effect per level of each array in `factors`.

    With no factors this is the plain OLS slope with an intercept. Raises when x
    has no variation left once the fixed effects are absorbed (for example x is
    constant within every group of one factor), since the slope is not
    identified then, and when there are fewer than two clusters.
    """
    yv = np.asarray(y, dtype=float)
    xv = np.asarray(x, dtype=float)
    if yv.ndim != 1 or xv.shape != yv.shape:
        raise ValueError(f"y and x must be 1-D and the same length, got {yv.shape} and {xv.shape}")
    n = yv.size
    if n < 3:
        raise ValueError(f"need at least 3 rows, got {n}")
    if not (np.all(np.isfinite(yv)) and np.all(np.isfinite(xv))):
        raise ValueError("y and x must be finite")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    coded = [_codes(f, n, f"factors[{i}]") for i, f in enumerate(factors)]
    x_t, it_x = _demean(xv, coded, tol=tol, max_iter=max_iter)
    y_t, it_y = _demean(yv, coded, tol=tol, max_iter=max_iter)
    sxx = float(x_t @ x_t)
    if sxx <= 1e-12 * max(float(xv @ xv), 1e-300):
        raise ValueError("x has no variation left after absorbing the fixed effects; the slope is not identified")
    slope = float(x_t @ y_t) / sxx
    resid = y_t - slope * x_t
    if clusters is None:
        cl, g = np.arange(n), n
    else:
        cl, g = _codes(clusters, n, "clusters")
    if g < 2:
        raise ValueError("need at least 2 clusters for a cluster-robust standard error")
    scores = np.bincount(cl, weights=x_t * resid, minlength=g)
    var = float(scores @ scores) / sxx**2 * g / (g - 1)
    se = math.sqrt(var)
    df = g - 1
    if se == 0.0:
        p = 0.0 if slope != 0.0 else 1.0
        half = 0.0
    else:
        p = min(1.0, 2.0 * t_sf(abs(slope) / se, df))
        half = t_ppf(0.5 + confidence / 2.0, df) * se
    return SlopeResult(slope=slope, se=se, low=slope - half, high=slope + half, confidence=confidence,
                       p_value=p, n=n, n_clusters=g, n_factors=len(coded), iterations=max(it_x, it_y))
