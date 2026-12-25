"""Meta-evaluation: how well does a metric agree with human ratings?

The data is a grid: `n_systems` systems each produce an output for the same
`n_inputs` inputs (documents, prompts), and every output has a metric score
and a human score. Both are given as `(n_systems, n_inputs)` arrays.

Three standard ways to correlate them (Deutsch et al., 2021, "A Statistical
Analysis of Summarization Evaluation Metrics using Resampling Methods"):

- `summary`: for each input, correlate metric and human across the systems,
  then average over inputs. Asks "for one document, does the metric rank the
  systems' outputs like people do?" Inputs where either score is constant
  across systems have no defined correlation and are skipped, as in G-Eval's
  and SummEval's meta-evaluation scripts.
- `system`: average each system's scores over inputs, then correlate the
  `n_systems` means. Asks "does the metric rank the systems like people do?"
- `global`: correlate all cells at once.

Confidence intervals come from a bootstrap that resamples systems, inputs or
both. Resampling only inputs treats the systems as fixed and understates the
uncertainty of a system-level correlation; resampling both is the default
because the conclusions are usually meant to hold for other systems and other
inputs (Deutsch et al. found it the only one of the three with close to
nominal coverage). Two-way resampling has no jackknife for BCa, so the
intervals are percentile intervals.

`compare_correlations` tests whether one metric correlates better than
another with the same human scores, which is the question a metric choice
actually turns on. The two correlations share the human scores and are
computed on the same outputs, so they are dependent; the test is a paired
permutation test that swaps the two metrics' (standardised) scores unit by
unit, and the interval for the difference uses the same bootstrap draws for
both metrics.

Only numpy is used. Kendall's tau is tau-b, which matches scipy's default.
"""

from __future__ import annotations

import logging
import warnings
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict

from .bootstrap import Interval, Seed, _rng

log = logging.getLogger(__name__)

CorrelationMethod = Literal["pearson", "spearman", "kendall"]
CorrelationLevel = Literal["summary", "system", "global"]
ResampleUnit = Literal["systems", "inputs", "both"]
SwapUnit = Literal["systems", "inputs", "cells"]

_METHODS = ("pearson", "spearman", "kendall")
_LEVELS = ("summary", "system", "global")
# Batched computations allocate about (chunk, n, n) floats for Kendall; keep that near 32 MB.
_CHUNK_ELEMENTS = 4_000_000


class MetaCorrelation(BaseModel):
    """A metric-human correlation with a bootstrap interval."""

    model_config = ConfigDict(frozen=True)

    level: CorrelationLevel
    method: CorrelationMethod
    resample: ResampleUnit
    n_systems: int
    n_inputs: int
    n_inputs_used: int  # inputs with a defined correlation (summary level), else n_inputs
    interval: Interval

    @property
    def estimate(self) -> float:
        return self.interval.estimate


class CorrelationComparison(BaseModel):
    """Is metric B's correlation with humans different from metric A's?"""

    model_config = ConfigDict(frozen=True)

    level: CorrelationLevel
    method: CorrelationMethod
    estimate_a: float
    estimate_b: float
    difference: Interval  # B minus A, bootstrap interval
    p_value: float  # two-sided paired permutation test
    n_permutations: int
    swap: SwapUnit


# ---------------------------------------------------------------------------
# Correlation along the last axis, batched


def rankdata(a: ArrayLike) -> np.ndarray:
    """Average ranks (1-based, ties share the mean rank) along the last axis."""
    x = np.asarray(a, dtype=float)
    if x.ndim == 0:
        raise ValueError("rankdata needs at least one dimension")
    n = x.shape[-1]
    if n == 0:
        return x.copy()
    order = np.argsort(x, axis=-1, kind="stable")
    s = np.take_along_axis(x, order, axis=-1)
    pos = np.broadcast_to(np.arange(n), s.shape)
    new_group = np.ones(s.shape, dtype=bool)
    new_group[..., 1:] = s[..., 1:] != s[..., :-1]
    end_group = np.ones(s.shape, dtype=bool)
    end_group[..., :-1] = new_group[..., 1:]
    start = np.maximum.accumulate(np.where(new_group, pos, 0), axis=-1)
    # End of each tie group: the same trick from the right.
    end = n - 1 - np.maximum.accumulate(np.where(end_group, n - 1 - pos, 0)[..., ::-1], axis=-1)[..., ::-1]
    avg = (start + end) / 2.0 + 1.0
    ranks = np.empty_like(s)
    np.put_along_axis(ranks, order, avg, axis=-1)
    return ranks


def _pearson(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xc = x - x.mean(axis=-1, keepdims=True)
    yc = y - y.mean(axis=-1, keepdims=True)
    num = np.sum(xc * yc, axis=-1)
    den = np.sqrt(np.sum(xc * xc, axis=-1) * np.sum(yc * yc, axis=-1))
    # A column that is constant up to rounding has no defined correlation.
    scale = np.maximum(np.abs(x).max(axis=-1), np.abs(y).max(axis=-1))
    tiny = den <= 1e-12 * np.maximum(scale, 1.0) ** 2
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    r = np.where(tiny, np.nan, r)
    return np.clip(r, -1.0, 1.0)


def _kendall_b(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    sx = np.sign(x[..., :, None] - x[..., None, :])
    sy = np.sign(y[..., :, None] - y[..., None, :])
    num = np.sum(sx * sy, axis=(-2, -1))
    den = np.sqrt(np.sum(np.abs(sx), axis=(-2, -1)) * np.sum(np.abs(sy), axis=(-2, -1)))
    with np.errstate(invalid="ignore", divide="ignore"):
        tau = num / den
    return np.where(den == 0, np.nan, tau)


def correlate(x: ArrayLike, y: ArrayLike, method: CorrelationMethod = "kendall") -> np.ndarray | float:
    """Correlation along the last axis; NaN where either side is constant.

    Accepts any leading batch shape. Kendall is O(n^2) in the last axis, which
    is fine for the per-input and per-system correlations it is meant for.
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if xa.shape != ya.shape:
        raise ValueError(f"x and y must have the same shape, got {xa.shape} and {ya.shape}")
    if xa.ndim == 0 or xa.shape[-1] < 2:
        raise ValueError("need at least 2 paired values along the last axis")
    if not (np.all(np.isfinite(xa)) and np.all(np.isfinite(ya))):
        raise ValueError("scores contain NaN or inf")
    if method == "pearson":
        out = _pearson(xa, ya)
    elif method == "spearman":
        out = _pearson(rankdata(xa), rankdata(ya))
    else:
        out = _kendall_b(xa, ya)
    return float(out) if np.ndim(out) == 0 else out


# ---------------------------------------------------------------------------
# Levels


def _check_grid(metric: ArrayLike, human: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    m, h = np.asarray(metric, dtype=float), np.asarray(human, dtype=float)
    if m.ndim != 2 or m.shape != h.shape:
        raise ValueError(f"metric and human must be 2-D (systems, inputs) arrays of the same shape, "
                         f"got {m.shape} and {h.shape}")
    if m.shape[0] < 2 or m.shape[1] < 1:
        raise ValueError(f"need at least 2 systems and 1 input, got shape {m.shape}")
    if not (np.all(np.isfinite(m)) and np.all(np.isfinite(h))):
        raise ValueError("scores contain NaN or inf")
    return m, h


def _level_batch(m: np.ndarray, h: np.ndarray, level: CorrelationLevel,
                 method: CorrelationMethod) -> tuple[np.ndarray, np.ndarray]:
    """Correlation for a batch of grids shaped (..., systems, inputs).

    Returns (correlation, number of inputs used) with the batch shape.
    """
    if level == "summary":
        per_input = correlate(np.swapaxes(m, -1, -2), np.swapaxes(h, -1, -2), method)
        per_input = np.asarray(per_input)
        used = np.sum(np.isfinite(per_input), axis=-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # "mean of empty slice" when no input is usable
            value = np.nanmean(per_input, axis=-1)
        return value, used
    n_inputs = np.full(m.shape[:-2], m.shape[-1])
    if level == "system":
        return np.asarray(correlate(m.mean(axis=-1), h.mean(axis=-1), method)), n_inputs
    flat = (*m.shape[:-2], m.shape[-2] * m.shape[-1])
    return np.asarray(correlate(m.reshape(flat), h.reshape(flat), method)), n_inputs


def level_correlation(metric: ArrayLike, human: ArrayLike, *, level: CorrelationLevel = "summary",
                      method: CorrelationMethod = "kendall") -> float:
    """Metric-human correlation of two (systems, inputs) grids at one level. NaN if undefined."""
    if level not in _LEVELS:
        raise ValueError(f"level must be one of {_LEVELS}, got {level!r}")
    m, h = _check_grid(metric, human)
    value, _ = _level_batch(m, h, level, method)
    return float(value)


# ---------------------------------------------------------------------------
# Resampling


def _draw(rng: np.random.Generator, k: int, n_sys: int, n_inp: int,
          resample: ResampleUnit) -> tuple[np.ndarray, np.ndarray]:
    if resample in ("systems", "both"):
        si = rng.integers(0, n_sys, size=(k, n_sys))
    else:
        si = np.broadcast_to(np.arange(n_sys), (k, n_sys))
    if resample in ("inputs", "both"):
        ii = rng.integers(0, n_inp, size=(k, n_inp))
    else:
        ii = np.broadcast_to(np.arange(n_inp), (k, n_inp))
    return si, ii


def _take(grid: np.ndarray, si: np.ndarray, ii: np.ndarray) -> np.ndarray:
    return grid[si[:, :, None], ii[:, None, :]]


def _chunk(n_sys: int, n_inp: int, level: CorrelationLevel, method: CorrelationMethod) -> int:
    if method == "kendall":
        per = {"summary": n_inp * n_sys * n_sys, "system": n_sys * n_sys,
               "global": (n_sys * n_inp) ** 2}[level]
    else:
        per = n_sys * n_inp
    return max(1, _CHUNK_ELEMENTS // max(per, n_sys * n_inp))


def _check_resample(level: CorrelationLevel, method: CorrelationMethod, resample: ResampleUnit,
                    confidence: float, n_resamples: int) -> None:
    if level not in _LEVELS:
        raise ValueError(f"level must be one of {_LEVELS}, got {level!r}")
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    if resample not in ("systems", "inputs", "both"):
        raise ValueError(f"resample must be 'systems', 'inputs' or 'both', got {resample!r}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")


def _percentile_interval(estimate: float, boot: np.ndarray, *, confidence: float, n_units: int) -> Interval:
    finite = boot[np.isfinite(boot)]
    n_invalid = int(boot.size - finite.size)
    if finite.size == 0:
        raise ValueError("the correlation was undefined on every resample")
    if n_invalid > 0.01 * boot.size:
        log.warning("correlation undefined on %d of %d resamples; the interval ignores them", n_invalid, boot.size)
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(finite, [alpha, 1.0 - alpha])
    return Interval(estimate=estimate, low=float(low), high=float(high), confidence=confidence,
                    method="percentile", n_units=n_units, n_resamples=int(boot.size), n_invalid=n_invalid)


def _n_units(n_sys: int, n_inp: int, resample: ResampleUnit) -> int:
    return {"systems": n_sys, "inputs": n_inp, "both": n_sys * n_inp}[resample]


def meta_correlation(metric: ArrayLike, human: ArrayLike, *, level: CorrelationLevel = "summary",
                     method: CorrelationMethod = "kendall", resample: ResampleUnit = "both",
                     confidence: float = 0.95, n_resamples: int = 1000, seed: Seed = 0) -> MetaCorrelation:
    """Correlation between metric and human grids with a bootstrap percentile interval."""
    _check_resample(level, method, resample, confidence, n_resamples)
    m, h = _check_grid(metric, human)
    n_sys, n_inp = m.shape
    est, used = _level_batch(m, h, level, method)
    if not np.isfinite(est):
        raise ValueError(f"{level}-level {method} correlation is undefined on these scores "
                         "(a side is constant everywhere it is computed)")
    rng = _rng(seed)
    boot = np.empty(n_resamples)
    step = _chunk(n_sys, n_inp, level, method)
    for start in range(0, n_resamples, step):
        k = min(step, n_resamples - start)
        si, ii = _draw(rng, k, n_sys, n_inp, resample)
        boot[start:start + k], _ = _level_batch(_take(m, si, ii), _take(h, si, ii), level, method)
    interval = _percentile_interval(float(est), boot, confidence=confidence,
                                    n_units=_n_units(n_sys, n_inp, resample))
    return MetaCorrelation(level=level, method=method, resample=resample, n_systems=n_sys, n_inputs=n_inp,
                           n_inputs_used=int(used), interval=interval)


def _standardise(grid: np.ndarray) -> np.ndarray:
    sd = grid.std()
    return (grid - grid.mean()) / sd if sd > 0 else grid - grid.mean()


def compare_correlations(metric_a: ArrayLike, metric_b: ArrayLike, human: ArrayLike, *,
                         level: CorrelationLevel = "summary", method: CorrelationMethod = "kendall",
                         resample: ResampleUnit = "both", swap: SwapUnit = "cells",
                         confidence: float = 0.95, n_resamples: int = 1000, n_permutations: int = 1000,
                         seed: Seed = 0) -> CorrelationComparison:
    """Paired comparison of two metrics' correlations with the same human scores.

    The interval is a bootstrap interval for corr(B) - corr(A), with both
    metrics evaluated on the same resampled systems and inputs. The p-value
    is a two-sided permutation test: each metric is standardised over the
    grid, then for every system, input or cell (`swap`) the two metrics'
    scores are exchanged with probability 1/2. Under the null hypothesis
    that the metrics are equally good, the labels "A" and "B" are
    exchangeable. Standardising puts the metrics on one scale so a swap
    doesn't change a cell's distribution just by units (Deutsch et al. 2021).
    """
    _check_resample(level, method, resample, confidence, n_resamples)
    if swap not in ("systems", "inputs", "cells"):
        raise ValueError(f"swap must be 'systems', 'inputs' or 'cells', got {swap!r}")
    if n_permutations < 1:
        raise ValueError(f"n_permutations must be positive, got {n_permutations}")
    a, h = _check_grid(metric_a, human)
    b, _ = _check_grid(metric_b, human)
    n_sys, n_inp = a.shape
    est_a, _ = _level_batch(a, h, level, method)
    est_b, _ = _level_batch(b, h, level, method)
    observed = float(est_b - est_a)
    if not np.isfinite(observed):
        raise ValueError(f"{level}-level {method} correlation is undefined for one of the metrics")

    rng = _rng(seed)
    step = _chunk(n_sys, n_inp, level, method)
    boot = np.empty(n_resamples)
    for start in range(0, n_resamples, step):
        k = min(step, n_resamples - start)
        si, ii = _draw(rng, k, n_sys, n_inp, resample)
        hs = _take(h, si, ii)
        ra, _ = _level_batch(_take(a, si, ii), hs, level, method)
        rb, _ = _level_batch(_take(b, si, ii), hs, level, method)
        boot[start:start + k] = rb - ra
    interval = _percentile_interval(observed, boot, confidence=confidence,
                                    n_units=_n_units(n_sys, n_inp, resample))

    za, zb = _standardise(a), _standardise(b)
    # The observed statistic on the standardised scores: identical for rank methods and Pearson,
    # because standardising is an increasing affine map of each metric.
    extreme = 0
    total = 0
    for start in range(0, n_permutations, step):
        k = min(step, n_permutations - start)
        if swap == "cells":
            flip = rng.random((k, n_sys, n_inp)) < 0.5
        elif swap == "systems":
            flip = np.broadcast_to((rng.random((k, n_sys)) < 0.5)[:, :, None], (k, n_sys, n_inp))
        else:
            flip = np.broadcast_to((rng.random((k, n_inp)) < 0.5)[:, None, :], (k, n_sys, n_inp))
        pa = np.where(flip, zb, za)
        pb = np.where(flip, za, zb)
        hb = np.broadcast_to(h, pa.shape)
        ra, _ = _level_batch(pa, hb, level, method)
        rb, _ = _level_batch(pb, hb, level, method)
        diff = rb - ra
        finite = np.isfinite(diff)
        extreme += int(np.sum(np.abs(diff[finite]) >= abs(observed) - 1e-12))
        total += int(np.sum(finite))
    p_value = (extreme + 1) / (total + 1)
    return CorrelationComparison(level=level, method=method, estimate_a=float(est_a), estimate_b=float(est_b),
                                 difference=interval, p_value=float(p_value), n_permutations=total, swap=swap)
