"""How many samples an eval needs, and what difference a given size can detect.

All formulas use the normal approximation for a paired mean difference:

    MDE = (z_{1 - alpha/2} + z_{power}) * sd_diff / sqrt(n)

`sd_diff` is the standard deviation of per-sample differences between the two
systems, which is usually much smaller than the standard deviation of either
system's scores, because both get the same questions right and wrong. The best
estimate of it comes from a pilot comparison: `mde_table(differences, ...)`.

For a 0/1 metric with discordance rate q (share of samples where exactly one
system is right) and true difference delta, sd_diff = sqrt(q - delta^2).

The approximation is checked by simulation with the permutation test in
`scripts/check_stats_calibration.py`. It is optimistic for small n and very
skewed differences; treat results below n = 30 as rough.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict

from .distributions import normal_ppf
from .paired import Alternative


class PowerRow(BaseModel):
    """Minimum detectable effect and CI half-width at one sample size."""

    model_config = ConfigDict(frozen=True)

    n: int
    mde: float  # smallest true mean difference detected with the requested power
    ci_halfwidth: float  # half-width of the CI on the mean difference at this n
    resampled_mde: float | None = None  # same, by resampling pilot differences (stats.resampled), if requested


def _z_alpha(alpha: float, alternative: Alternative) -> float:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return normal_ppf(1.0 - alpha / 2.0) if alternative == "two-sided" else normal_ppf(1.0 - alpha)


def _check(sd_diff: float, power: float) -> None:
    if not sd_diff >= 0 or math.isinf(sd_diff):
        raise ValueError(f"sd_diff must be a finite non-negative number, got {sd_diff}")
    if not 0.0 < power < 1.0:
        raise ValueError(f"power must be in (0, 1), got {power}")


def minimum_detectable_effect(sd_diff: float, n: int, *, alpha: float = 0.05, power: float = 0.8,
                              alternative: Alternative = "two-sided") -> float:
    """Smallest true mean difference a test at level `alpha` finds with probability `power`."""
    _check(sd_diff, power)
    if n < 2:
        raise ValueError(f"n must be at least 2, got {n}")
    return (_z_alpha(alpha, alternative) + normal_ppf(power)) * sd_diff / math.sqrt(n)


def required_sample_size(effect: float, sd_diff: float, *, alpha: float = 0.05, power: float = 0.8,
                         alternative: Alternative = "two-sided") -> int:
    """Paired samples needed to detect a true mean difference of `effect`."""
    _check(sd_diff, power)
    if effect == 0 or not math.isfinite(effect):
        raise ValueError("effect must be a non-zero finite number")
    n = ((_z_alpha(alpha, alternative) + normal_ppf(power)) * sd_diff / abs(effect)) ** 2
    # Without the tolerance, an n that is exact up to float rounding (20.000000000000004) rounds up to 21.
    return max(2, math.ceil(n - 1e-9))


def ci_halfwidth(sd: float, n: int, *, confidence: float = 0.95) -> float:
    """Normal-approximation half-width of a CI on a mean with standard deviation `sd`."""
    if n < 2:
        raise ValueError(f"n must be at least 2, got {n}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    return normal_ppf(0.5 + confidence / 2.0) * sd / math.sqrt(n)


def mde_table(differences: ArrayLike, sizes: list[int], *, alpha: float = 0.05, power: float = 0.8,
              alternative: Alternative = "two-sided") -> list[PowerRow]:
    """MDE at each dataset size, using the spread of observed paired differences from a pilot."""
    d = np.asarray(differences, dtype=float)
    if d.ndim != 1 or d.size < 2:
        raise ValueError("need at least 2 paired differences")
    sd = float(d.std(ddof=1))
    return [PowerRow(n=n, mde=minimum_detectable_effect(sd, n, alpha=alpha, power=power, alternative=alternative),
                     ci_halfwidth=ci_halfwidth(sd, n, confidence=1.0 - alpha))
            for n in sizes]
