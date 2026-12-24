"""Power and minimum detectable effect estimated by resampling pilot differences.

`power.minimum_detectable_effect` assumes the mean paired difference is normal. That
is fine for large n and smooth scores, but the day 8 calibration check found it
optimistic for 0/1 scores, and real judge scores are bounded, lumpy and often bimodal.

This module skips the formula. Given the per-sample differences from a pilot
comparison, it draws many datasets of size n from them, runs the actual test on each,
and counts rejections. Power is the share of datasets with p < alpha, reported with a
Wilson interval over trials.

To ask about an effect other than the pilot's own, the pilot has to be moved to a
different mean. Two ways (`effect_model`):

- `"shift"`: subtract the pilot mean and add the effect to every difference. Keeps
  the spread exactly, but moves every value, so for discrete scores the many exact
  zeros ("both systems right") become small non-zero differences. The sign-flip test
  then sees n informative pairs instead of a handful, and power comes out too high,
  just like the normal formula.
- `"tilt"`: exponential tilting (Efron 1981). Resample the pilot's own values with
  weights proportional to exp(lambda * d_i), lambda chosen so the weighted mean is the
  effect. Values never move, so ties stay ties and a 0/1 metric stays 0/1. The effect
  must lie strictly between the smallest and largest pilot difference.

`"auto"` (the default) tilts when the differences take at most 20 distinct values and
shifts otherwise. At the pilot's own mean (`shift=None`) both reproduce the pilot.

The same random numbers are reused for every effect (common random numbers), so a
power curve is smooth and `resampled_mde` can bisect on it. With shifting this costs
one comparison per effect; with tilting, one new matrix product per effect.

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
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from pydantic import BaseModel, ConfigDict

from .bootstrap import Interval, Seed, _rng
from .distributions import t_sf
from .paired import Alternative
from .proportion import wilson_ci

PowerTest = Literal["sign_flip", "t"]
EffectModel = Literal["auto", "shift", "tilt"]

# Keep each (trials x permutations) block near 8 MB of float64.
_BLOCK_ELEMENTS = 1_000_000
# "auto" tilts differences with at most this many distinct values.
AUTO_TILT_MAX_LEVELS = 20


class ResampledPower(BaseModel):
    """Estimated probability that the test rejects at this n and effect."""

    model_config = ConfigDict(frozen=True)

    n: int
    effect: float  # true mean difference the datasets were drawn with
    power: Interval  # Wilson interval over trials
    alpha: float
    alternative: Alternative
    test: PowerTest
    effect_model: Literal["shift", "tilt"]
    n_trials: int
    n_permutations: int | None  # sign-flip test only


class ResampledMDE(BaseModel):
    """Smallest effect (in the direction the test looks) detected with the target power."""

    model_config = ConfigDict(frozen=True)

    n: int
    mde: float
    target_power: float
    achieved_power: float  # resampled power at `mde`, at least `target_power`
    alpha: float
    alternative: Alternative
    test: PowerTest
    effect_model: Literal["shift", "tilt"]
    n_trials: int


def _validate(d: np.ndarray, n: int, n_trials: int, n_permutations: int, test: PowerTest, replace: bool) -> None:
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


def _resolve_model(d: np.ndarray, effect_model: EffectModel, replace: bool) -> Literal["shift", "tilt"]:
    if effect_model not in ("auto", "shift", "tilt"):
        raise ValueError(f"unknown effect_model {effect_model!r}")
    if effect_model == "auto":
        return "tilt" if replace and np.unique(d).size <= AUTO_TILT_MAX_LEVELS else "shift"
    if effect_model == "tilt" and not replace:
        raise ValueError("tilting needs resampling with replacement")
    return effect_model


def _sign_flip_p(observed: np.ndarray, permuted: np.ndarray, scale: np.ndarray, alternative: Alternative,
                 n_permutations: int) -> np.ndarray:
    tol = (1e-9 * scale)[:, None]
    obs = observed[:, None]
    if alternative == "two-sided":
        hits = np.abs(permuted) >= np.abs(obs) - tol
    elif alternative == "greater":
        hits = permuted >= obs - tol
    else:
        hits = permuted <= obs + tol
    return (hits.sum(axis=1) + 1.0) / (n_permutations + 1.0)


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


def _blocks(n_trials: int, n: int, n_permutations: int) -> list[tuple[int, int]]:
    # One sign matrix per block of trials: fresh enough that trials are close to
    # independent, shared enough to keep the products large and fast.
    size = max(1, _BLOCK_ELEMENTS // max(n * n_permutations // 64, 1))
    return [(start, min(n_trials, start + size)) for start in range(0, n_trials, size)]


class _ShiftDraws:
    """Centred resampled datasets. The permuted sums of `centred + effect` are
    `perm_centred + effect * sign_sums`, so any effect costs one comparison."""

    model: Literal["shift", "tilt"] = "shift"

    def __init__(self, d: np.ndarray, n: int, *, n_trials: int, n_permutations: int, test: PowerTest,
                 replace: bool, rng: np.random.Generator) -> None:
        self.n, self.test, self.n_trials, self.n_permutations = n, test, n_trials, n_permutations
        self.pilot_mean = float(d.mean())
        centred = d - self.pilot_mean
        if replace:
            idx = rng.integers(0, d.size, size=(n_trials, n))
        else:
            idx = np.argsort(rng.random((n_trials, d.size)), axis=1)[:, :n]
        x = centred[idx]
        self.sums = x.sum(axis=1)
        self.scale = np.abs(x).sum(axis=1) + abs(self.pilot_mean) * n + 1.0  # for the float tolerance
        if test == "t":
            self.sd = x.std(axis=1, ddof=1)
            return
        self.perm = np.empty((n_trials, n_permutations))
        self.sign_sums = np.empty((n_trials, n_permutations))
        for start, stop in _blocks(n_trials, n, n_permutations):
            signs = rng.integers(0, 2, size=(n_permutations, n)) * 2.0 - 1.0
            self.perm[start:stop] = x[start:stop] @ signs.T
            self.sign_sums[start:stop] = signs.sum(axis=1)

    def p_values(self, effect: float, alternative: Alternative) -> np.ndarray:
        observed = self.sums + effect * self.n
        if self.test == "t":
            return _t_p_values(observed / self.n, self.sd, self.n, alternative, self.scale / self.n)
        return _sign_flip_p(observed, self.perm + effect * self.sign_sums, self.scale, alternative,
                            self.n_permutations)


class _TiltDraws:
    """Datasets drawn from exponentially tilted weights over the pilot's distinct values.

    The uniforms and the sign-matrix seeds are fixed at construction, so every effect
    uses the same random numbers; only the inverse-CDF lookup and the products change.
    """

    model: Literal["shift", "tilt"] = "tilt"

    def __init__(self, d: np.ndarray, n: int, *, n_trials: int, n_permutations: int, test: PowerTest,
                 rng: np.random.Generator) -> None:
        self.n, self.test, self.n_trials, self.n_permutations = n, test, n_trials, n_permutations
        self.pilot_mean = float(d.mean())
        self.values, counts = np.unique(d, return_counts=True)
        self.log_counts = np.log(counts.astype(float))
        self.uniforms = rng.random((n_trials, n))
        self.block_seeds = [int(s) for s in rng.integers(0, 2**63 - 1, size=len(_blocks(n_trials, n, n_permutations)))]
        self._cache: dict[tuple[float, str], np.ndarray] = {}

    @property
    def lower(self) -> float:
        return float(self.values[0])

    @property
    def upper(self) -> float:
        return float(self.values[-1])

    def weights(self, effect: float) -> np.ndarray:
        """Probabilities over `values` with mean `effect`, by bisection on lambda."""
        v = self.values
        if v.size == 1:
            if abs(effect - v[0]) > 1e-9 * max(1.0, abs(v[0])):
                raise ValueError(f"all pilot differences equal {v[0]}; cannot tilt to {effect}")
            return np.ones(1)
        if not self.lower < effect < self.upper:
            raise ValueError(f"tilting can only reach effects strictly between {self.lower} and {self.upper}, "
                             f"got {effect}")

        def probs(lam: float) -> np.ndarray:
            logits = self.log_counts + lam * v
            w = np.exp(logits - logits.max())
            return w / w.sum()

        def mean_at(lam: float) -> float:
            return float(probs(lam) @ v)

        span = float(v[-1] - v[0])
        lo, hi = -1.0 / span, 1.0 / span
        while mean_at(lo) > effect:
            lo *= 2.0
        while mean_at(hi) < effect:
            hi *= 2.0
        for _ in range(200):
            mid = (lo + hi) / 2.0
            if mean_at(mid) < effect:
                lo = mid
            else:
                hi = mid
            if hi - lo <= 1e-12 * max(1.0, abs(mid)):
                break
        return probs((lo + hi) / 2.0)

    def p_values(self, effect: float, alternative: Alternative) -> np.ndarray:
        key = (effect, alternative)
        if key in self._cache:
            return self._cache[key]
        cdf = np.cumsum(self.weights(effect))
        cdf[-1] = 1.0
        x = self.values[np.minimum(np.searchsorted(cdf, self.uniforms, side="right"), self.values.size - 1)]
        observed = x.sum(axis=1)
        scale = np.abs(x).sum(axis=1) + 1.0
        if self.test == "t":
            out = _t_p_values(observed / self.n, x.std(axis=1, ddof=1), self.n, alternative, scale / self.n)
        else:
            permuted = np.empty((self.n_trials, self.n_permutations))
            for (start, stop), seed in zip(_blocks(self.n_trials, self.n, self.n_permutations), self.block_seeds,
                                           strict=True):
                signs = np.random.default_rng(seed).integers(0, 2, size=(self.n_permutations, self.n)) * 2.0 - 1.0
                permuted[start:stop] = x[start:stop] @ signs.T
            out = _sign_flip_p(observed, permuted, scale, alternative, self.n_permutations)
        self._cache[key] = out
        return out


_Draws = _ShiftDraws | _TiltDraws


def _make_draws(differences: ArrayLike, n: int, *, n_trials: int, n_permutations: int, test: PowerTest,
                replace: bool, effect_model: EffectModel, seed: Seed) -> _Draws:
    d = np.asarray(differences, dtype=float)
    _validate(d, n, n_trials, n_permutations, test, replace)
    model = _resolve_model(d, effect_model, replace)
    rng = _rng(seed)
    if model == "tilt":
        return _TiltDraws(d, n, n_trials=n_trials, n_permutations=n_permutations, test=test, rng=rng)
    return _ShiftDraws(d, n, n_trials=n_trials, n_permutations=n_permutations, test=test, replace=replace, rng=rng)


def _check_common(alpha: float, alternative: Alternative) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError(f"unknown alternative {alternative!r}")


def _power_at(draws: _Draws, effect: float, alpha: float, alternative: Alternative) -> Interval:
    rejections = int(np.sum(draws.p_values(effect, alternative) < alpha))
    return wilson_ci(rejections, draws.n_trials)


def _result(draws: _Draws, effect: float, alpha: float, alternative: Alternative) -> ResampledPower:
    return ResampledPower(n=draws.n, effect=effect, power=_power_at(draws, effect, alpha, alternative), alpha=alpha,
                          alternative=alternative, test=draws.test, effect_model=draws.model,
                          n_trials=draws.n_trials,
                          n_permutations=draws.n_permutations if draws.test == "sign_flip" else None)


def resampled_power(differences: ArrayLike, n: int, *, shift: float | None = None, alpha: float = 0.05,
                    alternative: Alternative = "two-sided", test: PowerTest = "sign_flip",
                    effect_model: EffectModel = "auto", n_trials: int = 1000, n_permutations: int = 2000,
                    replace: bool = True, seed: Seed = 0) -> ResampledPower:
    """Power of `test` at dataset size `n`, from the shape of pilot `differences` (B - A).

    `shift` is the true mean difference to assume; `None` uses the pilot's own mean,
    and `0.0` estimates the test's false positive rate on data shaped like the pilot.
    """
    _check_common(alpha, alternative)
    if shift is not None and not math.isfinite(shift):
        raise ValueError("shift must be finite")
    draws = _make_draws(differences, n, n_trials=n_trials, n_permutations=n_permutations, test=test,
                        replace=replace, effect_model=effect_model, seed=seed)
    return _result(draws, draws.pilot_mean if shift is None else float(shift), alpha, alternative)


def resampled_power_curve(differences: ArrayLike, n: int, shifts: Sequence[float], *, alpha: float = 0.05,
                          alternative: Alternative = "two-sided", test: PowerTest = "sign_flip",
                          effect_model: EffectModel = "auto", n_trials: int = 1000, n_permutations: int = 2000,
                          replace: bool = True, seed: Seed = 0) -> list[ResampledPower]:
    """`resampled_power` at several true differences, sharing one set of random numbers.

    Cheaper than calling `resampled_power` once per shift, and the common random numbers
    make the curve smooth. A shift of 0.0 gives the false positive rate.
    """
    _check_common(alpha, alternative)
    effects = [float(x) for x in shifts]
    if not effects or not all(math.isfinite(x) for x in effects):
        raise ValueError("shifts must be a non-empty list of finite numbers")
    draws = _make_draws(differences, n, n_trials=n_trials, n_permutations=n_permutations, test=test,
                        replace=replace, effect_model=effect_model, seed=seed)
    return [_result(draws, x, alpha, alternative) for x in effects]


def resampled_mde(differences: ArrayLike, n: int, *, power: float = 0.8, alpha: float = 0.05,
                  alternative: Alternative = "two-sided", test: PowerTest = "sign_flip",
                  effect_model: EffectModel = "auto", n_trials: int = 1000, n_permutations: int = 2000,
                  replace: bool = True, tol: float = 1e-4, seed: Seed = 0) -> ResampledMDE:
    """Smallest true difference detected with probability `power` at dataset size `n`.

    Searches effects in the direction the test is looking ("greater": positive, "less":
    negative, two-sided: the sign of the pilot mean, positive if it is 0), by bisection
    on the resampled power curve. With
    tilting the search cannot go past the largest (or smallest) pilot difference; if
    even that is not detected with the target power, a ValueError says so.
    """
    _check_common(alpha, alternative)
    if not 0.0 < power < 1.0:
        raise ValueError(f"power must be in (0, 1), got {power}")
    if tol <= 0:
        raise ValueError("tol must be positive")
    draws = _make_draws(differences, n, n_trials=n_trials, n_permutations=n_permutations, test=test,
                        replace=replace, effect_model=effect_model, seed=seed)
    if alternative == "two-sided":
        direction = -1.0 if draws.pilot_mean < 0 else 1.0
    else:
        direction = -1.0 if alternative == "less" else 1.0
    if isinstance(draws, _TiltDraws):
        bound = draws.upper if direction > 0 else -draws.lower
        if bound <= 0:
            raise ValueError("no pilot difference lies in the tested direction, so tilting cannot reach any effect")
        ceiling = bound * (1.0 - 1e-6)
    else:
        ceiling = math.inf

    def achieved(effect: float) -> float:
        return _power_at(draws, direction * effect, alpha, alternative).estimate

    sd = float(np.std(np.asarray(differences, dtype=float), ddof=1))
    hi = min(max(4.0 * sd / math.sqrt(n), tol), ceiling)
    while achieved(hi) < power:
        if hi >= ceiling:
            raise ValueError(f"even an effect of {direction * hi:.4g} is detected with power "
                             f"{achieved(hi):.3f} < {power} at n={n}")
        hi = min(hi * 2.0, ceiling)
        if hi > 1e12:  # pragma: no cover - shifting always gets there long before this
            raise ValueError("no finite effect reaches the target power")
    lo = 0.0
    while hi - lo > tol:
        mid = (lo + hi) / 2.0
        if achieved(mid) >= power:
            hi = mid
        else:
            lo = mid
    return ResampledMDE(n=n, mde=direction * hi, target_power=power, achieved_power=achieved(hi), alpha=alpha,
                        alternative=alternative, test=test, effect_model=draws.model, n_trials=n_trials)
