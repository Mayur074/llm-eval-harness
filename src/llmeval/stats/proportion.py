"""Confidence interval for a proportion (accuracy, exact match, pass rate).

The bootstrap fails for 0/1 scores in a specific, common case: a small eval where
every answer is right (or wrong). Every resample is then identical and the interval
collapses to a point. With 10 samples at 90% true accuracy that happens 35% of the
time (0.9**10), and the calibration check measured 66% coverage for a nominal 95% CI.

The Wilson score interval (Wilson 1927) inverts the score test instead of resampling,
so 10 out of 10 still gives a sensible [0.72, 1.0]. It is the interval Brown, Cai
and DasGupta (2001) recommend for small n.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from .bootstrap import Interval
from .distributions import normal_ppf


def wilson_ci(successes: int, n: int, *, confidence: float = 0.95) -> Interval:
    """Wilson score interval for a proportion; unlike the normal interval it stays in [0, 1], also at 0/n and n/n."""
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be between 0 and n={n}, got {successes}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    z = normal_ppf(0.5 + confidence / 2.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # Clamp float noise at the boundaries: 0 of n must give exactly 0 as the lower bound.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return Interval(estimate=p, low=low, high=high, confidence=confidence, method="wilson", n_units=n,
                    n_resamples=0)


def is_binary(values: ArrayLike) -> bool:
    """True when every value is exactly 0 or 1 (and there is at least one)."""
    x = np.asarray(values, dtype=float)
    return x.size > 0 and bool(np.all((x == 0.0) | (x == 1.0)))
