"""Diebold-Mariano test for comparing two forecasts of the same series.

Eval samples are independent; forecast errors are not. Errors of an hourly demand
forecast are autocorrelated, so the paired tests in `paired.py` would understate
the variance. Diebold and Mariano (1995) use the loss differential
d_t = loss_a(t) - loss_b(t) and estimate the long-run variance of its mean with
the first `horizon - 1` autocovariances. Harvey, Leybourne and Newbold (1997)
add a small-sample correction and compare against Student's t with n - 1 degrees
of freedom; that is the default here.

With horizon = 1 the corrected statistic equals the paired t statistic, which the
tests use as a check.
"""

from __future__ import annotations

import logging
import math

import numpy as np
from numpy.typing import ArrayLike

from .distributions import normal_cdf, t_sf
from .paired import Alternative, SignificanceResult

log = logging.getLogger(__name__)


def _autocovariance(d: np.ndarray, lag: int) -> float:
    centered = d - d.mean()
    return float(np.dot(centered[lag:], centered[: d.size - lag])) / d.size


def diebold_mariano(loss_a: ArrayLike, loss_b: ArrayLike, *, horizon: int = 1,
                    alternative: Alternative = "two-sided", small_sample: bool = True) -> SignificanceResult:
    """Test equal predictive accuracy of forecasts A and B.

    Losses are per time step (e.g. absolute or squared error), in time order.
    `alternative="greater"` tests whether B is more accurate (lower loss) than A.
    For a day-ahead hourly forecast issued once a day, `horizon` is up to 24 + lead hours.
    """
    la, lb = np.asarray(loss_a, dtype=float), np.asarray(loss_b, dtype=float)
    if la.ndim != 1 or la.shape != lb.shape:
        raise ValueError(f"losses must be 1-D and the same length, got {la.shape} and {lb.shape}")
    if not (np.all(np.isfinite(la)) and np.all(np.isfinite(lb))):
        raise ValueError("losses contain NaN or inf")
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    n = la.size
    if n <= horizon + 1:
        raise ValueError(f"need more than horizon + 1 = {horizon + 1} observations, got {n}")

    d = la - lb
    mean_d = float(d.mean())
    gammas = [_autocovariance(d, k) for k in range(horizon)]
    long_run = gammas[0] + 2.0 * sum(gammas[1:])
    method = "t" if small_sample else "normal"
    if long_run <= 0 and gammas[0] > 0:
        # The truncated sum can go negative for strongly negatively autocorrelated d. Bartlett
        # weights (Newey-West) always give a non-negative estimate.
        long_run = gammas[0] + 2.0 * sum((1.0 - k / horizon) * g for k, g in enumerate(gammas[1:], start=1))
        method += "+bartlett"
        log.info("DM variance was not positive with uniform weights; used Bartlett weights")
    if long_run <= 0:
        if mean_d == 0.0:
            return SignificanceResult(test="diebold_mariano", statistic=0.0, p_value=1.0, n=n,
                                      alternative=alternative, method=method)
        raise ValueError("loss differential is constant and non-zero; the test is undefined")

    stat = mean_d / math.sqrt(long_run / n)
    if small_sample:
        stat *= math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
        upper = t_sf(stat, n - 1)
    else:
        upper = 1.0 - normal_cdf(stat)
    # d > 0 means A has the larger loss, i.e. B is better.
    if alternative == "greater":
        p = upper
    elif alternative == "less":
        p = 1.0 - upper
    else:
        p = min(1.0, 2.0 * min(upper, 1.0 - upper))
    return SignificanceResult(test="diebold_mariano", statistic=stat, p_value=p, n=n,
                              alternative=alternative, method=method)
