"""Power and minimum detectable effect estimated by resampling pilot differences.

`power.minimum_detectable_effect` assumes the mean paired difference is normal. That
is fine for large n and smooth scores, but the day 8 calibration check found it
optimistic for 0/1 scores at n = 100 (power 0.74 where it promised 0.80), and real
judge scores are bounded, lumpy and often bimodal.

This module skips the formula. Given the per-sample differences from a pilot
comparison, it draws many datasets of size n from them, runs the actual test on each,
and counts rejections:

1. Centre the pilot differences, so their mean is 0 and only their shape is kept.
2. Add the effect being asked about (`shift`), or the pilot's own mean if none is given.
3. Draw `n_trials` datasets of size n (with replacement by default) and run the test.
4. Power is the share of datasets with p < alpha, reported with a Wilson interval.

The same resample indices and sign flips are reused for every shift (common random
numbers), so a power curve over shifts is smooth and `resampled_mde` can bisect on it.

The sign-flip test here is the same test as `paired_permutation_test`, vectorised over
trials. It is always Monte Carlo, with the (count + 1) / (B + 1) estimate, where the
single-run function switches to exact enumeration for up to 16 non-zero differences;
the two agree up to Monte Carlo error.

Limitation: the pilot's differences are treated as the population. With a small
pilot, the estimate inherits the pilot's sampling error, which no amount of
resampling removes.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict

from .bootstrap import Interval, Seed, _rng
from .distributions import t_sf
from .paired import Alternative
from .proportion import wilson_ci

PowerTest = Literal["sign_flip", "t"]

# Keep each (trials x permutations) block near 8 MB of float64.
_BLOCK_ELEMENTS = 1_000_000


class ResampledPower(BaseModel):
    """Estimated probability that the test rejects at this n and effect."""

    model_config = ConfigDict(frozen=True)

    n: int
    effect: float  # true mean difference the datasets were drawn with
    power: Interval  # Wilson interval over trials
    alpha: float
    alternative: Alternative
    test: PowerTest
    n_trials: int
    n_permutations: int | None  # sign-flip test only


class ResampledMDE(BaseModel):
    """Smallest effect (in the direction of the pilot's mean) detected with the target power."""

    model_config = ConfigDict(frozen=True)

    n: int
    mde: float
    target_power: float
    achieved_power: float  # resampled power at `mde`, at least `target_power`
    alpha: float
    alternative: Alternative
    test: PowerTest
    n_trials: int


class _Draws:
    """Resampled, centred datasets plus everything the tests need, computed once per n.

    For the sign-flip test the permuted sums of `centred + shift` are
    `perm_centred + shift * sign_sums`, so any shift costs one comparison, not a new
    matrix product.
    """

    def __init__(self, differences: ArrayLike, n: int, *, n_trials: int, n_permutations: int,
                 test: PowerTest, replace: bool, seed: Seed) -> None:
        d = np.asarray(differences, dtype=float)
        if d.ndim != 1 or d.size < 2:
            raise ValueError("need at least 2 pilot differences")
        if not np.all(np.isfinite(d)):
            raise ValueError("differences contain NaN or inf")
        if n < 2:
            raise ValueError(f"n must be at least 2, got {n}")
        if not replace and n > d.size:
            raise ValueError(f"cannot draw {n} samples without replacement from {d.size} differences")
        if n_trials < 1:
            raise ValueError(f"n_trials must be positive, got {n_trials}")
        if test not in ("sign_flip", "t"):
            raise ValueError(f"unknown test {test!r}")
        if test == "sign_flip" and n_permutations < 1:
            raise ValueError(f"n_permutations must be positive, got {n_permutations}")
        rng = _rng(seed)
        self.n, self.test, self.n_trials, self.n_permutations = n, test, n_trials, n_permutations
        self.pilot_mean = float(d.mean())
        centred = d - self.pilot_mean
        if replace:
            idx = rng.integers(0, d.size, size=(n_trials, n))
        else:
            idx = np.argsort(rng.random((n_trials, d.size)), axis=1)[:, :n]
        x = centred[idx]
        self.sums = x.sum(axis=1)  # observed sum of each centred dataset
        self.scale = np.abs(x).sum(axis=1) + abs(self.pilot_mean) * n + 1.0  # for the float tolerance
        if test == "t":
            self.sd = x.std(axis=1, ddof=1)
            return
        self.perm = np.empty((n_trials, n_permutations))
        self.sign_sums = np.empty((n_trials, n_permutations))
        block = max(1, _BLOCK_ELEMENTS // max(n * n_permutations // 64, 1))
        for start in range(0, n_trials, block):
            stop = min(n_trials, start + block)
            # One sign matrix per block of trials: fresh enough that trials are close to
            # independent, shared enough to keep the products large and fast.
            signs = rng.integers(0, 2, size=(n_permutations, n)) * 2.0 - 1.0
            self.perm[start:stop] = x[start:stop] @ signs.T
            self.sign_sums[start:stop] = np.broadcast_to(signs.sum(axis=1), (stop - start, n_permutations))

    def p_values(self, shift: float, alternative: Alternative) -> np.ndarray:
        observed = self.sums + shift * self.n
        if self.test == "t":
            return _t_p_values(observed / self.n, self.sd, self.n, alternative, self.scale / self.n)
        permuted = self.perm + shift * self.sign_sums
        tol = (1e-9 * self.scale)[:, None]
        obs = observed[:, None]
        if alternative == "two-sided":
            hits = np.abs(permuted) >= np.abs(obs) - tol
        elif alternative == "greater":
            hits = permuted >= obs - tol
        else:
            hits = permuted <= obs + tol
        return (hits.sum(axis=1) + 1.0) / (self.n_permutations + 1.0)


def _t_p_values(mean: np.ndarray, sd: np.ndarray, n: int, alternative: Alternative,
                magnitude: np.ndarray) -> np.ndarray:
    out = np.empty(mean.size)
    for i, (m, s, size) in enumerate(zip(mean, sd, magnitude, strict=True)):
        # Centring constant differences leaves float residue around 1e-17; without the
        # tolerance that residue reads as a perfectly consistent non-zero effect.
        tol = 1e-12 * size
        if abs(m) <= tol:
            m = 0.0
        if s <= tol:
            # Every difference identical: no doubt about the sign unless it is zero.
            same_side = m > 0 if alternative == "greater" else m < 0 if alternative == "less" else m != 0
            out[i] = 0.0 if same_side else 1.0
            continue
        t = m / (s / math.sqrt(n))
        if alternative == "two-sided":
            out[i] = min(1.0, 2.0 * t_sf(abs(t), n - 1))
        elif alternative == "greater":
            out[i] = t_sf(t, n - 1)
        else:
            out[i] = t_sf(-t, n - 1)
    return out


def _check_common(alpha: float, alternative: Alternative) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"unknown alternative {alternative!r}")


def _power_at(draws: _Draws, shift: float, alpha: float, alternative: Alternative) -> Interval:
    rejections = int(np.sum(draws.p_values(shift, alternative) < alpha))
    return wilson_ci(rejections, draws.n_trials)


def resampled_power(differences: ArrayLike, n: int, *, shift: float | None = None, alpha: float = 0.05,
                    alternative: Alternative = "two-sided", test: PowerTest = "sign_flip",
                    n_trials: int = 1000, n_permutations: int = 2000, replace: bool = True,
                    seed: Seed = 0) -> ResampledPower:
    """Power of `test` at dataset size `n`, from the shape of pilot `differences` (B - A).

    `shift` is the true mean difference to assume; `None` uses the pilot's own mean,
    and `0.0` estimates the test's false positive rate on data shaped like the pilot.
    """
    _check_common(alpha, alternative)
    draws = _Draws(differences, n, n_trials=n_trials, n_permutations=n_permutations, test=test,
                   replace=replace, seed=seed)
    effect = draws.pilot_mean if shift is None else float(shift)
    if not math.isfinite(effect):
        raise ValueError("shift must be finite")
    return ResampledPower(n=n, effect=effect, power=_power_at(draws, effect, alpha, alternative), alpha=alpha,
                          alternative=alternative, test=test, n_trials=n_trials,
                          n_permutations=n_permutations if test == "sign_flip" else None)


def resampled_mde(differences: ArrayLike, n: int, *, power: float = 0.8, alpha: float = 0.05,
                  alternative: Alternative = "two-sided", test: PowerTest = "sign_flip", n_trials: int = 1000,
                  n_permutations: int = 2000, replace: bool = True, tol: float = 1e-4,
                  seed: Seed = 0) -> ResampledMDE:
    """Smallest true difference detected with probability `power` at dataset size `n`.

    Searches shifts in the direction the test is looking (positive for two-sided and
    "greater", negative for "less"), by bisection on the resampled power curve.
    """
    _check_common(alpha, alternative)
    if not 0.0 < power < 1.0:
        raise ValueError(f"power must be in (0, 1), got {power}")
    if tol <= 0:
        raise ValueError("tol must be positive")
    draws = _Draws(differences, n, n_trials=n_trials, n_permutations=n_permutations, test=test,
                   replace=replace, seed=seed)
    direction = -1.0 if alternative == "less" else 1.0

    def achieved(effect: float) -> float:
        return _power_at(draws, direction * effect, alpha, alternative).estimate

    sd = float(np.std(np.asarray(differences, dtype=float), ddof=1))
    hi = max(4.0 * sd / math.sqrt(n), tol)
    for _ in range(60):
        if achieved(hi) >= power:
            break
        hi *= 2.0
    else:  # pragma: no cover - only for degenerate inputs such as all-zero differences
        raise ValueError("no finite effect reaches the target power; are all differences zero?")
    lo = 0.0
    while hi - lo > tol:
        mid = (lo + hi) / 2.0
        if achieved(mid) >= power:
            hi = mid
        else:
            lo = mid
    return ResampledMDE(n=n, mde=direction * hi, target_power=power, achieved_power=achieved(hi), alpha=alpha,
                        alternative=alternative, test=test, n_trials=n_trials)
