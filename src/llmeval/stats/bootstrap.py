"""Bootstrap confidence intervals.

Two entry points:

- `bootstrap_ci(values)` for a mean, the common case (accuracy, mean F1, mean judge
  score). It is vectorized, and with `clusters=` it resamples whole groups, for
  data where rows are not independent (sentences of one answer, several questions
  about one document). The clustered estimate is the ratio of sums, which is the
  mean over all rows.
- `bootstrap_stat(statistic, n_units)` for anything else (AUROC, precision, a
  difference of two ratios). The statistic gets an array of unit indices and
  computes whatever it wants from them, so several arrays can be resampled together.

Both default to BCa (bias-corrected and accelerated, Efron 1987), which has better
coverage than the plain percentile interval when the statistic is skewed or bounded,
e.g. accuracy near 0 or 1. BCa needs a jackknife, one extra statistic call per unit.
When BCa can't be computed (every resample on one side of the estimate, or a
degenerate acceleration) the percentile interval is used and `method` says so.
`scripts/check_stats_calibration.py` measures the actual coverage of both.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict

from .distributions import normal_cdf, normal_ppf

log = logging.getLogger(__name__)

Method = Literal["bca", "percentile"]
IntervalMethod = Literal["bca", "percentile", "wilson"]
# An int, a sequence of ints (e.g. [base_seed, trial], for independent streams), or a Generator to share.
Seed = int | Sequence[int] | np.random.Generator | None

# Vectorized resampling allocates (chunk, n) index arrays; keep each chunk near 8 MB of int64.
_CHUNK_ELEMENTS = 1_000_000
# Above this share of non-finite resamples the interval is reported but a warning is logged.
_INVALID_WARN_SHARE = 0.01


class Interval(BaseModel):
    """A point estimate with a two-sided confidence interval."""

    model_config = ConfigDict(frozen=True)

    estimate: float
    low: float
    high: float
    confidence: float
    method: IntervalMethod
    n_units: int  # what was resampled: samples, or clusters when clustered
    n_resamples: int  # 0 for intervals that don't resample (Wilson)
    n_invalid: int = 0  # resamples where the statistic was NaN/inf (e.g. AUROC with one class), ignored

    @property
    def width(self) -> float:
        return self.high - self.low

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    def __str__(self) -> str:
        return f"{self.estimate:.4f} [{self.low:.4f}, {self.high:.4f}]"


def _rng(seed: Seed) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _check_args(confidence: float, n_resamples: int, n_units: int) -> None:
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")
    if n_units < 2:
        raise ValueError(f"need at least 2 units to bootstrap, got {n_units}")


def resample_indices(n: int, n_resamples: int, seed: Seed = 0) -> Iterator[np.ndarray]:
    """Yield `n_resamples` arrays of `n` indices drawn with replacement, one at a time."""
    rng = _rng(seed)
    for _ in range(n_resamples):
        yield rng.integers(0, n, n)


def _acceleration(jack: np.ndarray) -> float:
    d = jack.mean() - jack
    denom = 6.0 * float(np.sum(d * d)) ** 1.5
    return float(np.sum(d**3)) / denom if denom > 0 else 0.0


def _interval(estimate: float, boot: np.ndarray, jack: np.ndarray | None, *, confidence: float,
              method: Method, n_units: int) -> Interval:
    finite = np.isfinite(boot)
    valid = boot[finite]
    n_invalid = int(boot.size - valid.size)
    if valid.size == 0:
        raise ValueError("the statistic was not finite on any resample")
    if n_invalid > _INVALID_WARN_SHARE * boot.size:
        log.warning("statistic was undefined on %d of %d resamples; the interval ignores them",
                    n_invalid, boot.size)
    common = dict(estimate=float(estimate), confidence=confidence, n_units=n_units,
                  n_resamples=int(boot.size), n_invalid=n_invalid)

    if np.all(valid == valid[0]):
        # No sampling variation at all (every sample scored the same). The interval is the point.
        return Interval(low=float(valid[0]), high=float(valid[0]), method="percentile", **common)

    alpha = (1.0 - confidence) / 2.0
    quantiles = [alpha, 1.0 - alpha]
    used: Method = "percentile"
    if method == "bca" and jack is not None and np.isfinite(estimate) and np.all(np.isfinite(jack)):
        # Ties count half: with discrete scores (exact match) many resamples equal the estimate,
        # and counting them all as "below" would bias z0 upward.
        share_below = (np.sum(valid < estimate) + 0.5 * np.sum(valid == estimate)) / valid.size
        if 0.0 < share_below < 1.0:
            z0 = normal_ppf(share_below)
            a = _acceleration(jack)
            adjusted = []
            for q in quantiles:
                zq = z0 + normal_ppf(q)
                denom = 1.0 - a * zq
                if denom <= 0:
                    break
                adjusted.append(normal_cdf(z0 + zq / denom))
            else:
                quantiles, used = adjusted, "bca"
        if used != "bca":
            log.debug("BCa not defined here (estimate outside the bootstrap distribution); using percentile")
    low, high = np.quantile(valid, quantiles)
    return Interval(low=float(low), high=float(high), method=used, **common)


def bootstrap_ci(values: ArrayLike, *, clusters: ArrayLike | None = None, confidence: float = 0.95,
                 n_resamples: int = 2000, method: Method = "bca", seed: Seed = 0) -> Interval:
    """Confidence interval for the mean of `values`.

    With `clusters` (one label per value), whole clusters are resampled and the
    estimate is the overall mean (sum of values / number of values).
    """
    x = np.asarray(values, dtype=float)
    if x.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if not np.all(np.isfinite(x)):
        raise ValueError("values contain NaN or inf")
    if clusters is None:
        sums, counts = x, np.ones_like(x)
    else:
        labels = np.asarray(clusters)
        if labels.shape != x.shape:
            raise ValueError(f"clusters has shape {labels.shape}, values has {x.shape}")
        _, inverse = np.unique(labels, return_inverse=True)
        sums = np.bincount(inverse, weights=x)
        counts = np.bincount(inverse).astype(float)
    n = sums.size
    _check_args(confidence, n_resamples, n)

    rng = _rng(seed)
    estimate = sums.sum() / counts.sum()
    boot = np.empty(n_resamples)
    chunk = max(1, _CHUNK_ELEMENTS // n)
    for start in range(0, n_resamples, chunk):
        k = min(chunk, n_resamples - start)
        idx = rng.integers(0, n, size=(k, n))
        boot[start:start + k] = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    jack = (sums.sum() - sums) / (counts.sum() - counts) if method == "bca" else None
    return _interval(estimate, boot, jack, confidence=confidence, method=method, n_units=n)


def bootstrap_stat(statistic: Callable[[np.ndarray], float], n_units: int, *, confidence: float = 0.95,
                   n_resamples: int = 2000, method: Method = "bca", seed: Seed = 0) -> Interval:
    """Confidence interval for any statistic of `n_units` resampling units.

    `statistic(idx)` receives an integer array of unit indices (with repeats) and
    returns a float. It is called once on `arange(n_units)` for the estimate,
    `n_resamples` times on bootstrap draws and, for BCa, `n_units` times on
    leave-one-out index sets. NaN results are allowed and excluded.
    """
    _check_args(confidence, n_resamples, n_units)
    everything = np.arange(n_units)
    estimate = float(statistic(everything))
    boot = np.fromiter((statistic(idx) for idx in resample_indices(n_units, n_resamples, seed)),
                       dtype=float, count=n_resamples)
    jack = None
    if method == "bca":
        jack = np.fromiter((statistic(np.delete(everything, i)) for i in range(n_units)),
                           dtype=float, count=n_units)
    return _interval(estimate, boot, jack, confidence=confidence, method=method, n_units=n_units)
