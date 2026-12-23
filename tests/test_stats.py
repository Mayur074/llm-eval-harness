import math

import numpy as np
import pytest

from llmeval.stats import (
    Interval,
    bootstrap_ci,
    bootstrap_stat,
    ci_halfwidth,
    diebold_mariano,
    holm_adjust,
    is_binary,
    mde_table,
    metric_intervals,
    minimum_detectable_effect,
    paired_bootstrap_ci,
    paired_permutation_test,
    required_sample_size,
    resample_indices,
    wilson_ci,
)
from llmeval.stats.distributions import normal_ppf, regularized_incomplete_beta, t_cdf, t_sf
from llmeval.types import RunResult, SampleResult

# ---------------------------------------------------------------- distributions


def test_t_distribution_matches_scipy():
    st = pytest.importorskip("scipy.stats")
    for df in (1, 2, 3.5, 7, 30, 250, 5000):
        for t in (-40, -5, -2.1, -0.3, 0.0, 0.01, 1.0, 1.96, 3.3, 12, 80):
            assert t_sf(t, df) == pytest.approx(st.t.sf(t, df), rel=1e-9, abs=1e-14)
            assert t_cdf(t, df) == pytest.approx(st.t.cdf(t, df), rel=1e-9, abs=1e-14)


def test_incomplete_beta_matches_scipy():
    sp = pytest.importorskip("scipy.special")
    for a, b in [(0.5, 0.5), (1, 1), (2.5, 7), (50, 0.5), (300, 400)]:
        for x in (1e-6, 0.01, 0.3, 0.5, 0.77, 0.999):
            assert regularized_incomplete_beta(a, b, x) == pytest.approx(sp.betainc(a, b, x), rel=1e-9, abs=1e-14)


def test_t_edge_cases():
    assert t_sf(math.inf, 5) == 0.0 and t_sf(-math.inf, 5) == 1.0
    assert math.isnan(t_sf(math.nan, 5))
    assert t_sf(0.0, 3) == pytest.approx(0.5)
    assert t_sf(1.3, 4) == pytest.approx(1 - t_sf(-1.3, 4))
    with pytest.raises(ValueError):
        t_sf(1.0, 0)
    with pytest.raises(ValueError):
        regularized_incomplete_beta(1, 1, 1.5)
    with pytest.raises(ValueError):
        normal_ppf(1.0)


# ---------------------------------------------------------------- bootstrap


def test_bootstrap_mean_is_centred_on_the_sample_mean_and_reproducible():
    x = np.random.default_rng(0).exponential(size=50)
    ci = bootstrap_ci(x, seed=3)
    assert ci.estimate == pytest.approx(x.mean())
    assert ci.low < ci.estimate < ci.high
    assert ci == bootstrap_ci(x, seed=3)
    assert ci != bootstrap_ci(x, seed=4)
    assert ci.n_units == 50 and ci.n_resamples == 2000 and ci.method == "bca"


def test_vectorized_mean_and_generic_statistic_draw_the_same_resamples():
    x = np.random.default_rng(1).normal(size=37)
    for method in ("percentile", "bca"):
        fast = bootstrap_ci(x, method=method, n_resamples=500, seed=9)
        slow = bootstrap_stat(lambda idx: float(x[idx].mean()), len(x), method=method, n_resamples=500, seed=9)
        assert fast.low == pytest.approx(slow.low, abs=1e-12) and fast.high == pytest.approx(slow.high, abs=1e-12)


def test_percentile_interval_is_the_quantiles_of_the_resampled_means():
    x = np.arange(20, dtype=float)
    means = [x[i].mean() for i in resample_indices(20, 300, seed=5)]
    ci = bootstrap_ci(x, method="percentile", n_resamples=300, seed=5)
    assert (ci.low, ci.high) == pytest.approx(tuple(np.quantile(means, [0.025, 0.975])))


def test_bca_agrees_with_scipy_on_skewed_data():
    st = pytest.importorskip("scipy.stats")
    x = np.random.default_rng(2).exponential(size=40)
    ours = bootstrap_ci(x, n_resamples=20_000, seed=0)
    ref = st.bootstrap((x,), np.mean, n_resamples=20_000, method="BCa", random_state=0).confidence_interval
    # Different random draws, so only Monte Carlo agreement is expected.
    assert ours.low == pytest.approx(ref.low, abs=0.02) and ours.high == pytest.approx(ref.high, abs=0.03)
    # On right-skewed data BCa shifts the interval right of the percentile one.
    pct = bootstrap_ci(x, method="percentile", n_resamples=20_000, seed=0)
    assert ours.high > pct.high and ours.low > pct.low


def test_higher_confidence_gives_a_wider_interval():
    x = np.random.default_rng(3).normal(size=60)
    assert bootstrap_ci(x, confidence=0.99).width > bootstrap_ci(x, confidence=0.9).width


def test_constant_scores_give_a_zero_width_interval():
    ci = bootstrap_ci([1.0] * 10)
    assert (ci.estimate, ci.low, ci.high, ci.method) == (1.0, 1.0, 1.0, "percentile")


def test_binary_scores_stay_inside_zero_one():
    ci = bootstrap_ci([0] * 47 + [1] * 3)
    assert 0.0 <= ci.low < 0.06 < ci.high <= 1.0


@pytest.mark.parametrize("bad", [[1.0], [], [1.0, math.nan], [[1.0, 2.0]]])
def test_bootstrap_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        bootstrap_ci(bad)


@pytest.mark.parametrize("kwargs", [{"confidence": 1.0}, {"confidence": 0.0}, {"n_resamples": 0}])
def test_bootstrap_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, 2.0, 3.0], **kwargs)


def test_clusters_of_one_reproduce_the_plain_bootstrap():
    x = np.random.default_rng(4).normal(size=30)
    assert bootstrap_ci(x, clusters=np.arange(30), seed=1) == bootstrap_ci(x, seed=1)


def test_clustered_estimate_is_the_overall_mean_and_the_interval_is_wider_with_correlated_rows():
    rng = np.random.default_rng(5)
    # 40 documents, 10 questions each; scores within a document share a document effect.
    doc_effect = rng.normal(size=40)
    clusters = np.repeat(np.arange(40), 10)
    x = doc_effect[clusters] + 0.3 * rng.normal(size=400)
    naive = bootstrap_ci(x)
    clustered = bootstrap_ci(x, clusters=clusters)
    assert clustered.estimate == pytest.approx(x.mean())
    assert clustered.n_units == 40
    assert clustered.width > 2 * naive.width


def test_clusters_must_match_values():
    with pytest.raises(ValueError, match="clusters"):
        bootstrap_ci([1.0, 2.0, 3.0], clusters=[0, 1])


def test_bca_falls_back_to_percentile_when_the_estimate_is_outside_the_resamples():
    # Share of distinct units: 1.0 on the full sample, below 1 on every resample (they repeat rows).
    def stat(idx):
        return len(set(idx.tolist())) / 25

    ci = bootstrap_stat(stat, 25, n_resamples=200)
    assert ci.method == "percentile" and ci.estimate == 1.0 and ci.high < 1.0


def test_undefined_resamples_are_counted_and_skipped():
    labels = np.array([1] + [0] * 9)

    def positive_rate_among_labelled(idx):  # undefined when the single positive isn't drawn
        return 1.0 if labels[idx].any() else math.nan

    ci = bootstrap_stat(positive_rate_among_labelled, 10, n_resamples=400, method="percentile")
    assert 0 < ci.n_invalid < 400  # P(no positive drawn) = 0.9**10, about 35%
    with pytest.raises(ValueError, match="not finite"):
        bootstrap_stat(lambda idx: math.nan, 10, n_resamples=10)


def test_interval_helpers():
    ci = Interval(estimate=0.5, low=0.4, high=0.7, confidence=0.95, method="bca", n_units=10, n_resamples=100)
    assert ci.width == pytest.approx(0.3) and ci.contains(0.4) and not ci.contains(0.71)
    assert str(ci) == "0.5000 [0.4000, 0.7000]"


# ---------------------------------------------------------------- paired tests


def test_sign_flip_test_on_binary_scores_is_the_exact_mcnemar_test():
    st = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(6)
    for _ in range(40):
        n = int(rng.integers(5, 40))
        a, b = rng.integers(0, 2, n), rng.integers(0, 2, n)
        d = b - a
        if not d.any():
            continue
        ours = paired_permutation_test(a, b, exact_max_nonzero=20)
        if ours.method == "exact":
            ref = st.binomtest(int((d == 1).sum()), int((d != 0).sum())).pvalue
            assert ours.p_value == pytest.approx(ref, rel=1e-12)


def test_exact_p_values_for_all_positive_differences():
    a, b = np.zeros(10), np.ones(10)
    assert paired_permutation_test(a, b).p_value == pytest.approx(2 / 1024)
    assert paired_permutation_test(a, b, alternative="greater").p_value == pytest.approx(1 / 1024)
    assert paired_permutation_test(a, b, alternative="less").p_value == pytest.approx(1.0)


def test_monte_carlo_never_reports_zero_and_is_close_to_exact():
    rng = np.random.default_rng(7)
    a = rng.normal(size=100)
    huge = paired_permutation_test(a, a + 5, n_resamples=999)
    assert huge.method == "monte_carlo" and huge.p_value == pytest.approx(1 / 1000)

    a, b = rng.normal(size=16), rng.normal(size=16) + 0.4
    exact = paired_permutation_test(a, b)
    mc = paired_permutation_test(a, b, exact_max_nonzero=0, n_resamples=50_000)
    assert exact.method == "exact" and mc.method == "monte_carlo"
    assert mc.p_value == pytest.approx(exact.p_value, abs=0.01)


def test_permutation_test_is_symmetric_and_reproducible():
    rng = np.random.default_rng(8)
    a, b = rng.random(80), rng.random(80)
    ab, ba = paired_permutation_test(a, b, seed=1), paired_permutation_test(b, a, seed=1)
    assert ab.p_value == pytest.approx(ba.p_value) and ab.statistic == pytest.approx(-ba.statistic)
    assert ab == paired_permutation_test(a, b, seed=1)


def test_identical_scores_give_p_one():
    r = paired_permutation_test([0.2, 0.5, 1.0], [0.2, 0.5, 1.0])
    assert r.p_value == 1.0 and r.statistic == 0.0


def test_permutation_test_holds_its_size_under_the_null():
    rng = np.random.default_rng(9)
    rejections = sum(
        paired_permutation_test(rng.random(40), rng.random(40), n_resamples=500, seed=i).p_value < 0.05
        for i in range(300)
    )
    # Expected 15 of 300; a binomial 99.9% range is roughly 4 to 30.
    assert 4 <= rejections <= 30


@pytest.mark.parametrize("kwargs", [{"alternative": "bigger"}, {"n_resamples": 0}, {"exact_max_nonzero": 25}])
def test_permutation_test_rejects_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        paired_permutation_test([0, 1], [1, 1], **kwargs)


@pytest.mark.parametrize(("a", "b"), [([1, 2], [1]), ([], []), ([1, math.nan], [1, 2])])
def test_paired_inputs_are_validated(a, b):
    with pytest.raises(ValueError):
        paired_permutation_test(a, b)


def test_paired_bootstrap_ci_is_on_the_difference():
    rng = np.random.default_rng(10)
    a = rng.random(200)
    b = a + 0.1 + 0.05 * rng.normal(size=200)
    ci = paired_bootstrap_ci(a, b)
    assert ci.estimate == pytest.approx(np.mean(b - a)) and ci.contains(0.1) and not ci.contains(0.0)


def test_holm_adjustment():
    assert holm_adjust([0.01, 0.04, 0.03, 0.2]) == pytest.approx([0.04, 0.09, 0.09, 0.2])
    assert holm_adjust([0.5, 0.6]) == pytest.approx([1.0, 1.0])
    assert holm_adjust([]) == []
    p = np.random.default_rng(11).random(12)
    adj = holm_adjust(p.tolist())
    assert all(x >= y for x, y in zip(adj, p, strict=True))
    order = np.argsort(p)
    assert np.all(np.diff(np.asarray(adj)[order]) >= 0)  # adjusted values keep the raw order
    with pytest.raises(ValueError):
        holm_adjust([0.1, 1.2])


# ---------------------------------------------------------------- power


def test_mde_formula_and_inverse():
    assert minimum_detectable_effect(1.0, 100) == pytest.approx((1.959964 + 0.841621) / 10, rel=1e-5)
    for n in (20, 137, 1000):
        mde = minimum_detectable_effect(0.4, n)
        assert required_sample_size(mde, 0.4) == n
    assert minimum_detectable_effect(1.0, 100, alternative="greater") < minimum_detectable_effect(1.0, 100)
    assert minimum_detectable_effect(1.0, 100, power=0.9) > minimum_detectable_effect(1.0, 100)
    assert required_sample_size(-0.1, 0.5) == required_sample_size(0.1, 0.5)


def test_mde_halves_when_n_quadruples():
    assert minimum_detectable_effect(0.5, 800) == pytest.approx(minimum_detectable_effect(0.5, 200) / 2)


@pytest.mark.parametrize("call", [
    lambda: minimum_detectable_effect(-1.0, 10),
    lambda: minimum_detectable_effect(1.0, 1),
    lambda: minimum_detectable_effect(1.0, 10, power=1.0),
    lambda: minimum_detectable_effect(1.0, 10, alpha=0.0),
    lambda: required_sample_size(0.0, 1.0),
    lambda: ci_halfwidth(1.0, 1),
    lambda: mde_table([1.0], [10]),
])
def test_power_functions_validate_arguments(call):
    with pytest.raises(ValueError):
        call()


def test_mde_table_uses_the_sample_sd_of_the_pilot_differences():
    d = [0, 1, 0, -1, 0, 1, 1, 0]
    sd = float(np.std(d, ddof=1))
    rows = mde_table(d, [50, 200])
    assert [r.n for r in rows] == [50, 200]
    assert rows[0].mde == pytest.approx(minimum_detectable_effect(sd, 50))
    assert rows[1].ci_halfwidth == pytest.approx(1.959964 * sd / math.sqrt(200), rel=1e-5)


# ---------------------------------------------------------------- Diebold-Mariano


def test_dm_with_horizon_one_is_the_paired_t_test():
    st = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(12)
    la, lb = rng.normal(size=60) ** 2, (0.8 * rng.normal(size=60)) ** 2
    dm = diebold_mariano(la, lb)
    ref = st.ttest_rel(la, lb)
    assert dm.statistic == pytest.approx(ref.statistic, rel=1e-10)
    assert dm.p_value == pytest.approx(ref.pvalue, rel=1e-8)


def test_dm_multi_step_matches_the_formula():
    d = np.array([0.5, 0.7, 0.9, 1.0, 0.6, 0.2, -0.1, 0.1, 0.4, 0.8])
    n, h = d.size, 3
    c = d - d.mean()
    gammas = [np.dot(c[k:], c[: n - k]) / n for k in range(h)]
    expected = d.mean() / math.sqrt((gammas[0] + 2 * (gammas[1] + gammas[2])) / n)
    expected *= math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    r = diebold_mariano(d, np.zeros(n), horizon=h)
    assert r.statistic == pytest.approx(expected) and r.method == "t"
    assert r.p_value == pytest.approx(2 * t_sf(abs(expected), n - 1))


def test_dm_alternatives_and_direction():
    rng = np.random.default_rng(13)
    worse, better = 1.0 + rng.random(80), rng.random(80)
    greater = diebold_mariano(worse, better, alternative="greater")  # is B more accurate?
    less = diebold_mariano(worse, better, alternative="less")
    assert greater.statistic > 0 and greater.p_value < 1e-6
    assert greater.p_value + less.p_value == pytest.approx(1.0)
    normal = diebold_mariano(worse, better, small_sample=False)
    assert normal.method == "normal"


def test_dm_uses_bartlett_weights_when_the_uniform_estimate_is_negative():
    d = np.tile([1.0, -1.0], 30) + 0.01 * np.random.default_rng(14).normal(size=60) + 0.05
    r = diebold_mariano(d, np.zeros(60), horizon=2)
    assert r.method == "t+bartlett" and 0 <= r.p_value <= 1


def test_dm_degenerate_and_invalid_inputs():
    assert diebold_mariano([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]).p_value == 1.0
    with pytest.raises(ValueError, match="constant"):
        diebold_mariano([2.0, 2.0, 2.0], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="observations"):
        diebold_mariano([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], horizon=2)
    with pytest.raises(ValueError):
        diebold_mariano([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        diebold_mariano([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], horizon=0)


# ---------------------------------------------------------------- proportions and run summaries


def test_wilson_matches_the_closed_form_and_handles_all_or_nothing():
    ci = wilson_ci(3, 8)
    assert (ci.low, ci.high) == pytest.approx((0.13684, 0.69425), abs=1e-5)
    perfect = wilson_ci(10, 10)
    assert perfect.high == 1.0 and perfect.low == pytest.approx(0.72246, abs=1e-5)
    zero = wilson_ci(0, 10)
    assert zero.low == 0.0 and zero.high == pytest.approx(1 - 0.72246, abs=1e-5)
    assert ci.method == "wilson" and ci.n_resamples == 0


def test_wilson_agrees_with_scipy():
    st = pytest.importorskip("scipy.stats")
    for k, n in [(0, 5), (1, 7), (13, 40), (199, 200), (500, 1000)]:
        lo, hi = st.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
        ci = wilson_ci(k, n)
        assert (ci.low, ci.high) == pytest.approx((lo, hi), abs=1e-12)


@pytest.mark.parametrize(("k", "n", "conf"), [(1, 0, 0.95), (5, 4, 0.95), (-1, 4, 0.95), (1, 4, 1.0)])
def test_wilson_validates(k, n, conf):
    with pytest.raises(ValueError):
        wilson_ci(k, n, confidence=conf)


def test_is_binary():
    assert is_binary([0, 1, 1.0]) and not is_binary([0, 0.5]) and not is_binary([])


def _result(scores: dict[str, list[float]]) -> RunResult:
    n = len(next(iter(scores.values())))
    samples = [SampleResult(sample_id=str(i), input="q", output="a", references=[],
                            scores={k: v[i] for k, v in scores.items()}) for i in range(n)]
    return RunResult(model_name="m", dataset_name="d", samples=samples,
                     aggregates={k: float(np.mean(v)) for k, v in scores.items()})


def test_metric_intervals_pick_wilson_for_binary_and_bootstrap_otherwise():
    res = _result({"em": [1, 1, 1, 1, 1], "f1": [1.0, 0.5, 0.25, 1.0, 0.0]})
    cis = metric_intervals(res)
    assert cis["em"].method == "wilson" and cis["em"].low < 1.0 == cis["em"].high
    assert cis["f1"].method in ("bca", "percentile")
    assert cis["f1"].estimate == pytest.approx(res.aggregates["f1"])
    assert metric_intervals(_result({"em": [1.0]})) == {}


# ------------------------------------------------------------------ two-sample permutation test


def test_two_sample_exact_matches_scipy_one_sided():
    from scipy import stats as sps

    from llmeval.stats import two_sample_permutation_test

    rng = np.random.default_rng(3)
    x, y = rng.normal(0.4, 1, 7), rng.normal(0, 1, 6)

    def diff(a, b, axis):
        return a.mean(axis=axis) - b.mean(axis=axis)

    for alt in ("greater", "less"):
        ours = two_sample_permutation_test(x, y, alternative=alt)
        ref = sps.permutation_test((x, y), diff, permutation_type="independent", alternative=alt).pvalue
        assert ours.method == "exact" and ours.p_value == pytest.approx(ref, abs=1e-12)


def test_two_sample_monte_carlo_close_to_exact():
    from llmeval.stats import two_sample_permutation_test

    rng = np.random.default_rng(4)
    x, y = rng.normal(0.5, 1, 9), rng.normal(0, 1, 8)
    exact = two_sample_permutation_test(x, y)
    mc = two_sample_permutation_test(x, y, n_resamples=40_000, exact_max_splits=0, seed=1)
    assert mc.method == "monte_carlo" and mc.p_value == pytest.approx(exact.p_value, abs=0.01)


def test_two_sample_large_groups_agree_with_t_test():
    from scipy import stats as sps

    from llmeval.stats import two_sample_permutation_test

    rng = np.random.default_rng(5)
    x, y = rng.normal(0.3, 1, 150), rng.normal(0, 1, 200)
    p = two_sample_permutation_test(x, y, n_resamples=20_000).p_value
    assert p == pytest.approx(sps.ttest_ind(x, y).pvalue, abs=0.01)


def test_two_sample_size_under_the_null():
    from llmeval.stats import two_sample_permutation_test

    rng = np.random.default_rng(6)
    rejections = 0
    for _ in range(300):
        x, y = rng.random(40) < 0.7, rng.random(25) < 0.7
        rejections += two_sample_permutation_test(x, y, n_resamples=999, seed=rng).p_value < 0.05
    assert rejections / 300 < 0.09  # nominal 0.05; Monte Carlo SE about 0.013


def test_two_sample_edge_cases():
    from llmeval.stats import two_sample_permutation_test

    assert two_sample_permutation_test([1, 1, 1], [1, 1]).p_value == 1.0
    assert two_sample_permutation_test([1.0], [0.0]).p_value == 1.0  # 2 splits, both as extreme
    with pytest.raises(ValueError):
        two_sample_permutation_test([], [1.0])
    with pytest.raises(ValueError):
        two_sample_permutation_test([np.nan], [1.0])
    with pytest.raises(ValueError):
        two_sample_permutation_test([1.0], [0.0], alternative="bigger")
    mc = two_sample_permutation_test(np.arange(30.0), np.arange(30.0) + 100, exact_max_splits=0, n_resamples=99)
    assert mc.p_value == pytest.approx(1 / 100)  # never exactly 0
