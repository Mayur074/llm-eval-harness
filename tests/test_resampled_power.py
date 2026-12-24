"""Tests for power and MDE estimated by resampling pilot differences."""

from __future__ import annotations

import numpy as np
import pytest

from llmeval.compare import format_power, power_analysis
from llmeval.stats import (
    minimum_detectable_effect,
    paired_permutation_test,
    resampled_mde,
    resampled_power,
    resampled_power_curve,
)
from llmeval.stats.power import PowerRow


def _pilot(n: int = 400, seed: int = 0) -> np.ndarray:
    """0/1-style paired differences: 30% discordant, slightly favouring B."""
    rng = np.random.default_rng(seed)
    return rng.choice([-1.0, 0.0, 1.0], size=n, p=[0.13, 0.70, 0.17])


@pytest.mark.parametrize("test", ["sign_flip", "t"])
def test_false_positive_rate_is_near_alpha_for_continuous_differences(test):
    d = np.random.default_rng(0).gamma(2.0, 1.0, size=400) - 1.8  # skewed, continuous
    res = resampled_power(d, 100, shift=0.0, test=test, n_trials=2000, seed=1)
    assert res.effect == 0.0 and res.effect_model == "shift"
    assert 0.03 < res.power.estimate < 0.08


def test_tilting_keeps_discrete_differences_discrete_and_the_test_conservative():
    """With 70% ties the sign-flip test is conservative; shifting hides that, tilting does not."""
    d = _pilot()
    tilted = resampled_power(d, 100, shift=0.0, n_trials=3000, seed=1)
    shifted = resampled_power(d, 100, shift=0.0, effect_model="shift", n_trials=3000, seed=1)
    assert tilted.effect_model == "tilt"
    assert tilted.power.high < 0.05  # conservative, as day 8's simulation found for 0/1 scores
    assert shifted.power.low <= 0.05 <= shifted.power.high  # every pair non-zero after shifting
    # Shifting overstates power for discrete data in the same way the normal formula does.
    t = resampled_power(d, 100, shift=0.05, n_trials=3000, seed=2).power.estimate
    s = resampled_power(d, 100, shift=0.05, effect_model="shift", n_trials=3000, seed=2).power.estimate
    assert s > t + 0.03


def test_tilt_weights_hit_the_target_mean_on_the_pilot_support():
    from llmeval.stats.resampled import _TiltDraws

    d = _pilot()
    draws = _TiltDraws(d, 50, n_trials=5, n_permutations=5, test="sign_flip", rng=np.random.default_rng(0))
    assert list(draws.values) == [-1.0, 0.0, 1.0]
    for target in (-0.5, 0.0, float(d.mean()), 0.3, 0.9):
        w = draws.weights(target)
        assert w @ draws.values == pytest.approx(target, abs=1e-9)
        assert np.all(w > 0) and w.sum() == pytest.approx(1.0)
    # At the pilot's own mean the tilt is the identity: the pilot's own frequencies.
    w0 = draws.weights(float(d.mean()))
    assert w0 == pytest.approx(np.unique(d, return_counts=True)[1] / d.size, abs=1e-9)
    for out_of_range in (-1.0, 1.0, 1.5):
        with pytest.raises(ValueError, match="strictly between"):
            draws.weights(out_of_range)


def test_auto_picks_tilt_only_for_few_levels_with_replacement():
    d_cont = np.random.default_rng(0).normal(size=100)
    assert resampled_power(d_cont, 30, n_trials=10).effect_model == "shift"
    assert resampled_power(_pilot(), 30, n_trials=10).effect_model == "tilt"
    assert resampled_power(_pilot(), 30, n_trials=10, replace=False).effect_model == "shift"
    with pytest.raises(ValueError, match="with replacement"):
        resampled_power(_pilot(), 30, effect_model="tilt", replace=False)
    with pytest.raises(ValueError):
        resampled_power(_pilot(), 30, effect_model="stretch")


def test_tilted_mde_stops_at_the_edge_of_the_support():
    d = np.array([0.0] * 95 + [1.0] * 5)  # B only ever wins or ties
    with pytest.raises(ValueError, match="no pilot difference"):
        resampled_mde(d, 20, alternative="less")
    with pytest.raises(ValueError, match="detected with power"):
        resampled_mde(d, 2, n_trials=200)  # two samples can never reach p < 0.05
    mde = resampled_mde(d, 100, n_trials=500)
    assert 0 < mde.mde < 1 and mde.effect_model == "tilt"


def test_default_shift_is_the_pilot_mean():
    d = _pilot()
    res = resampled_power(d, 200)
    assert res.effect == pytest.approx(d.mean())


def test_power_grows_with_n_and_with_effect():
    d = _pilot()
    small = resampled_power(d, 50, shift=0.08, seed=3).power.estimate
    large = resampled_power(d, 400, shift=0.08, seed=3).power.estimate
    assert small < large
    weak = resampled_power(d, 200, shift=0.03, seed=3).power.estimate
    strong = resampled_power(d, 200, shift=0.12, seed=3).power.estimate
    assert weak < strong
    assert resampled_power(d, 400, shift=0.3).power.estimate == 1.0


def test_one_sided_alternatives_look_in_their_own_direction():
    d = _pilot()
    up = resampled_power(d, 200, shift=0.1, alternative="greater").power.estimate
    wrong_way = resampled_power(d, 200, shift=0.1, alternative="less").power.estimate
    two_sided = resampled_power(d, 200, shift=0.1).power.estimate
    assert wrong_way < 0.01
    assert up >= two_sided  # a one-sided test is more powerful in its direction


def test_sign_flip_p_values_match_the_single_run_test():
    """The vectorised test must reject the same datasets as `paired_permutation_test`."""
    d = np.random.default_rng(7).normal(0.05, 0.3, size=60)
    res = resampled_power(d, 40, shift=0.1, n_trials=60, n_permutations=4000, seed=11)
    # Rebuild the same datasets and test each one with the reference implementation.
    rng = np.random.default_rng(11)
    idx = rng.integers(0, d.size, size=(60, 40))
    datasets = (d - d.mean())[idx] + 0.1
    ref = [paired_permutation_test(np.zeros(40), x, n_resamples=4000, seed=i).p_value for i, x in enumerate(datasets)]
    ref_rate = float(np.mean(np.asarray(ref) < 0.05))
    # Monte Carlo p-values differ near the boundary, so allow a couple of datasets to disagree.
    assert abs(res.power.estimate - ref_rate) <= 3 / 60


def test_t_and_sign_flip_agree_on_smooth_data():
    d = np.random.default_rng(2).normal(0.0, 1.0, size=500)
    a = resampled_power(d, 100, shift=0.25, test="t", n_trials=1500, seed=4).power.estimate
    b = resampled_power(d, 100, shift=0.25, test="sign_flip", n_trials=1500, seed=4).power.estimate
    assert abs(a - b) < 0.05


def test_without_replacement_at_full_size_gives_the_pilot_every_time():
    d = _pilot(100)
    res = resampled_power(d, 100, shift=0.0, replace=False, n_trials=50)
    # Every draw is a permutation of the same centred data, so every trial reaches the same verdict.
    assert res.power.estimate in (0.0, 1.0)
    with pytest.raises(ValueError, match="without replacement"):
        resampled_power(d, 101, replace=False)


def test_identical_differences_have_power_one_for_t_and_zero_without_effect():
    d = np.full(30, 0.2)
    assert resampled_power(d, 20, test="t").power.estimate == 1.0
    assert resampled_power(d, 20, shift=0.0, test="t", effect_model="shift").power.estimate == 0.0
    assert resampled_power(d, 20).power.estimate == 1.0
    with pytest.raises(ValueError, match="cannot tilt"):
        resampled_power(d, 20, shift=0.0)  # one distinct value: auto tilts, and there is nothing to reweight


def test_resampled_mde_matches_the_normal_formula_for_smooth_data():
    d = np.random.default_rng(5).normal(0.0, 1.0, size=2000)
    for n in (50, 200):
        res = resampled_mde(d, n, n_trials=2000, seed=6)
        formula = minimum_detectable_effect(float(d.std(ddof=1)), n)
        assert res.mde == pytest.approx(formula, rel=0.08)
        assert res.achieved_power >= 0.8


def test_resampled_mde_hits_its_target_power_and_respects_direction():
    d = _pilot()
    up = resampled_mde(d, 150, seed=8)
    check = resampled_power(d, 150, shift=up.mde, seed=8).power.estimate
    assert check == pytest.approx(up.achieved_power)
    assert check >= 0.8
    just_below = resampled_power(d, 150, shift=up.mde - 0.01, seed=8).power.estimate
    assert just_below < check
    down = resampled_mde(d, 150, alternative="less", seed=8)
    assert down.mde < 0
    assert resampled_mde(-d, 150, seed=8).mde < 0  # two-sided follows the pilot's sign


@pytest.mark.parametrize("kwargs", [
    {"n": 1},
    {"alpha": 0.0},
    {"alpha": 1.0},
    {"n_trials": 0},
    {"n_permutations": 0},
    {"test": "wilcoxon"},
    {"alternative": "bigger"},
    {"shift": float("nan")},
])
def test_resampled_power_validates_arguments(kwargs):
    args = {"n": 50, **kwargs}
    with pytest.raises(ValueError):
        resampled_power(_pilot(), **args)


@pytest.mark.parametrize("bad", [[1.0], [], [[1.0, 2.0]], [0.1, float("inf")]])
def test_resampled_power_rejects_bad_pilots(bad):
    with pytest.raises(ValueError):
        resampled_power(bad, 10)


def test_resampled_mde_validates_arguments():
    with pytest.raises(ValueError):
        resampled_mde(_pilot(), 50, power=1.0)
    with pytest.raises(ValueError):
        resampled_mde(_pilot(), 50, tol=0)


def test_seed_makes_results_reproducible():
    d = _pilot()
    assert resampled_power(d, 80, seed=3) == resampled_power(d, 80, seed=3)
    assert resampled_mde(d, 80, seed=3) == resampled_mde(d, 80, seed=3)


def test_power_curve_matches_single_calls_and_is_monotone():
    d = _pilot()
    shifts = [0.0, 0.02, 0.05, 0.1, 0.2]
    curve = resampled_power_curve(d, 120, shifts, seed=9)
    assert [c.effect for c in curve] == shifts
    singles = [resampled_power(d, 120, shift=x, seed=9).power.estimate for x in shifts]
    assert [c.power.estimate for c in curve] == singles
    powers = [c.power.estimate for c in curve]
    assert powers == sorted(powers)
    with pytest.raises(ValueError):
        resampled_power_curve(d, 120, [])
    with pytest.raises(ValueError):
        resampled_power_curve(d, 120, [0.1, float("inf")])


# ---------------------------------------------------------------- power_analysis / format_power


class _FakeRun:
    """Just enough of a RunRecord for power_analysis."""

    def __init__(self, run_id: str, scores: list[float]) -> None:
        from llmeval.types import RunResult, SampleResult

        samples = [SampleResult(sample_id=str(i), input="", output="", references=[], scores={"em": s})
                   for i, s in enumerate(scores)]
        self.result = RunResult.model_construct(samples=samples, aggregates={"em": float(np.mean(scores))})
        self.manifest = type("M", (), {"run_id": run_id})()


def test_power_analysis_adds_resampled_mde_only_when_asked():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 2, size=200).astype(float)
    b = np.where(rng.random(200) < 0.2, 1 - a, a)
    ra, rb = _FakeRun("a", a.tolist()), _FakeRun("b", b.tolist())
    plain = power_analysis(ra, rb, [50, 200])
    assert all(r.resampled_mde is None for r in plain.metrics[0].rows)
    assert "resampled" not in format_power(plain)
    rich = power_analysis(ra, rb, [50, 200], resample_trials=300)
    rows = rich.metrics[0].rows
    assert all(r.resampled_mde is not None and r.resampled_mde > 0 for r in rows)
    assert rows[0].resampled_mde > rows[1].resampled_mde
    text = format_power(rich)
    assert "MDE (resampled)" in text and "300 datasets" in text
    with pytest.raises(ValueError, match="two runs"):
        power_analysis(ra, None, [50], resample_trials=100)
    with pytest.raises(ValueError):
        power_analysis(ra, rb, [50], resample_trials=-1)


def test_power_analysis_skips_resampling_when_runs_are_identical():
    run = _FakeRun("a", [0.0, 1.0] * 20)
    res = power_analysis(run, _FakeRun("b", [0.0, 1.0] * 20), [30], resample_trials=50)
    assert res.metrics[0].rows[0].resampled_mde is None
    assert "n/a" in format_power(res)


def test_power_analysis_shows_na_when_tilting_cannot_reach_an_effect():
    a = [1.0] * 40
    b = [1.0] * 38 + [0.0] * 2  # B only ever loses
    res = power_analysis(_FakeRun("a", a), _FakeRun("b", b), [3, 30], resample_trials=200)
    small, large = res.metrics[0].rows
    assert small.resampled_mde is None  # 3 samples can never give p < 0.05
    assert large.resampled_mde is not None and large.resampled_mde > 0


def test_power_row_stays_backward_compatible():
    row = PowerRow.model_validate({"n": 10, "mde": 0.1, "ci_halfwidth": 0.05})
    assert row.resampled_mde is None
