"""Tests for metric-human correlation (meta-evaluation) statistics."""

from __future__ import annotations

import numpy as np
import pytest

from llmeval.stats import compare_correlations, correlate, level_correlation, meta_correlation, rankdata


def _grid(n_sys: int = 8, n_inp: int = 30, noise: float = 1.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic grid: a metric that tracks a latent quality, and human ratings that track it too."""
    rng = np.random.default_rng(seed)
    quality = rng.normal(size=(n_sys, 1)) + rng.normal(size=(n_sys, n_inp))
    human = quality + rng.normal(size=quality.shape) * 0.5
    metric = quality + rng.normal(size=quality.shape) * noise
    return metric, human


# --- rankdata and correlate -------------------------------------------------


def test_rankdata_averages_ties_like_scipy():
    st = pytest.importorskip("scipy.stats")
    x = np.random.default_rng(0).integers(0, 4, size=(20, 13)).astype(float)
    np.testing.assert_array_equal(rankdata(x), st.rankdata(x, axis=-1))
    np.testing.assert_array_equal(rankdata([3.0, 1.0, 3.0, 2.0]), [3.5, 1.0, 3.5, 2.0])


def test_rankdata_all_equal_and_empty():
    np.testing.assert_array_equal(rankdata([5.0, 5.0, 5.0]), [2.0, 2.0, 2.0])
    assert rankdata(np.zeros((3, 0))).shape == (3, 0)
    with pytest.raises(ValueError):
        rankdata(1.0)


@pytest.mark.parametrize("method", ["pearson", "spearman", "kendall"])
def test_correlate_matches_scipy_with_ties(method):
    st = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(1)
    x = rng.integers(0, 4, size=(40, 16)).astype(float)
    y = rng.integers(0, 5, size=(40, 16)).astype(float) + 0.3 * x
    ref_fn = {"pearson": st.pearsonr, "spearman": st.spearmanr, "kendall": st.kendalltau}[method]
    ours = correlate(x, y, method)
    for row, (a, b) in enumerate(zip(x, y, strict=True)):
        expected = ref_fn(a, b)[0]
        if np.isnan(expected):
            assert np.isnan(ours[row])
        else:
            assert ours[row] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("method", ["pearson", "spearman", "kendall"])
def test_correlate_is_nan_for_a_constant_side(method):
    assert np.isnan(correlate([1.0, 1.0, 1.0], [1.0, 2.0, 3.0], method))
    assert np.isnan(correlate([1.0, 2.0, 3.0], [0.2, 0.2, 0.2], method))


def test_correlate_treats_rounding_residue_as_constant():
    # 0.1 * 3 and 0.3 differ in the last bit; Pearson must not read that as a perfect correlation.
    assert np.isnan(correlate([0.1 * 3, 0.3, 0.3], [1.0, 2.0, 3.0], "pearson"))


def test_correlate_scalar_and_batch_shapes():
    assert isinstance(correlate([1, 2, 3], [1, 2, 4], "kendall"), float)
    assert correlate(np.zeros((2, 3, 5)) + np.arange(5), np.zeros((2, 3, 5)) + np.arange(5), "spearman").shape == (2, 3)


def test_perfect_and_reversed_order():
    x = np.arange(10.0)
    for method in ("pearson", "spearman", "kendall"):
        assert correlate(x, 2 * x + 1, method) == pytest.approx(1.0)
        assert correlate(x, -x, method) == pytest.approx(-1.0)


@pytest.mark.parametrize("bad", [
    ([1.0], [1.0]),  # one value
    ([1.0, 2.0], [1.0, 2.0, 3.0]),  # shape mismatch
    ([1.0, np.nan, 2.0], [1.0, 2.0, 3.0]),
])
def test_correlate_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        correlate(*bad)


def test_correlate_rejects_unknown_method():
    with pytest.raises(ValueError, match="method"):
        correlate([1, 2, 3], [1, 2, 3], "cosine")  # type: ignore[arg-type]


# --- levels ----------------------------------------------------------------


def test_summary_level_is_mean_of_per_input_correlations_skipping_undefined():
    st = pytest.importorskip("scipy.stats")
    metric, human = _grid(n_sys=6, n_inp=10, seed=3)
    human[:, 4] = 2.0  # constant human score on one input: no correlation defined there
    expected = np.mean([st.kendalltau(metric[:, j], human[:, j])[0] for j in range(10) if j != 4])
    assert level_correlation(metric, human, level="summary", method="kendall") == pytest.approx(expected)


def test_system_level_correlates_system_means():
    st = pytest.importorskip("scipy.stats")
    metric, human = _grid(seed=4)
    expected = st.spearmanr(metric.mean(axis=1), human.mean(axis=1))[0]
    assert level_correlation(metric, human, level="system", method="spearman") == pytest.approx(expected)


def test_global_level_correlates_all_cells():
    st = pytest.importorskip("scipy.stats")
    metric, human = _grid(seed=5)
    expected = st.pearsonr(metric.ravel(), human.ravel())[0]
    assert level_correlation(metric, human, level="global", method="pearson") == pytest.approx(expected)


def test_level_correlation_validates_grids():
    with pytest.raises(ValueError, match="2-D"):
        level_correlation(np.zeros(5), np.zeros(5))
    with pytest.raises(ValueError, match="at least 2 systems"):
        level_correlation(np.zeros((1, 5)), np.zeros((1, 5)))
    with pytest.raises(ValueError, match="level"):
        level_correlation(np.zeros((3, 3)), np.zeros((3, 3)), level="corpus")  # type: ignore[arg-type]


def test_summary_level_with_no_usable_input_is_nan():
    metric = np.random.default_rng(0).normal(size=(4, 3))
    assert np.isnan(level_correlation(metric, np.ones((4, 3)), level="summary"))


# --- bootstrap intervals ---------------------------------------------------------


def test_meta_correlation_interval_contains_estimate_and_is_reproducible():
    metric, human = _grid(seed=6)
    a = meta_correlation(metric, human, n_resamples=300, seed=11)
    b = meta_correlation(metric, human, n_resamples=300, seed=11)
    assert a == b
    assert a.interval.low <= a.estimate <= a.interval.high
    assert a.interval.method == "percentile" and a.n_inputs_used == 30
    assert a.interval.n_units == 8 * 30


def test_resampling_systems_widens_the_system_level_interval():
    # With systems fixed, only input noise is left; with systems resampled, the
    # interval must also cover which systems happened to be in the study.
    metric, human = _grid(n_sys=8, n_inp=40, noise=1.5, seed=7)
    inputs = meta_correlation(metric, human, level="system", method="pearson", resample="inputs",
                              n_resamples=500, seed=0)
    both = meta_correlation(metric, human, level="system", method="pearson", resample="both",
                            n_resamples=500, seed=0)
    assert both.interval.width > inputs.interval.width


def test_meta_correlation_rejects_undefined_estimate_and_bad_args():
    metric = np.random.default_rng(0).normal(size=(4, 3))
    with pytest.raises(ValueError, match="undefined"):
        meta_correlation(metric, np.ones((4, 3)))
    metric, human = _grid()
    with pytest.raises(ValueError, match="resample"):
        meta_correlation(metric, human, resample="cells")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="confidence"):
        meta_correlation(metric, human, confidence=1.0)
    with pytest.raises(ValueError, match="n_resamples"):
        meta_correlation(metric, human, n_resamples=0)


def test_bootstrap_interval_covers_the_population_value_most_of_the_time():
    # Small coverage check: draw grids from one population, compare against its summary-level tau.
    rng = np.random.default_rng(0)
    big_metric, big_human = _grid(n_sys=8, n_inp=4000, seed=99)
    truth = level_correlation(big_metric, big_human, level="summary", method="kendall")
    covered = 0
    reps = 40
    for r in range(reps):
        cols = rng.choice(4000, size=40, replace=False)
        res = meta_correlation(big_metric[:, cols], big_human[:, cols], resample="inputs", n_resamples=300, seed=r)
        covered += res.interval.contains(truth)
    assert covered >= 33  # nominal 95%: 38 of 40 expected; 33 leaves room for chance


# --- comparing two metrics ------------------------------------------------------


def test_compare_detects_a_clearly_better_metric():
    metric_good, human = _grid(noise=0.3, seed=8)
    rng = np.random.default_rng(8)
    metric_bad = metric_good + rng.normal(size=metric_good.shape) * 3.0
    c = compare_correlations(metric_bad, metric_good, human, n_resamples=300, n_permutations=300, seed=0)
    assert c.estimate_b > c.estimate_a
    assert c.difference.estimate == pytest.approx(c.estimate_b - c.estimate_a)
    assert c.difference.low > 0
    assert c.p_value < 0.01


def test_compare_identical_metrics_gives_zero_difference_and_p_one():
    metric, human = _grid(seed=9)
    c = compare_correlations(metric, metric.copy(), human, n_resamples=100, n_permutations=200, seed=0)
    assert c.difference.estimate == 0.0
    assert c.p_value == 1.0


def test_compare_is_invariant_to_a_monotone_rescaling_for_rank_methods():
    metric_a, human = _grid(seed=10)
    metric_b, _ = _grid(seed=11)
    plain = compare_correlations(metric_a, metric_b, human, n_resamples=50, n_permutations=200, seed=3)
    scaled = compare_correlations(metric_a, 100 * metric_b + 7, human, n_resamples=50, n_permutations=200, seed=3)
    assert plain.difference.estimate == pytest.approx(scaled.difference.estimate)
    assert plain.p_value == pytest.approx(scaled.p_value)


@pytest.mark.parametrize("swap", ["cells", "systems", "inputs"])
def test_permutation_test_false_positive_rate_is_not_inflated(swap):
    # Two equally good metrics. 60 replications is a smoke test, not a calibration
    # (scripts/summeval_correlation.py's write-up reports a 1,000-replication check).
    rng = np.random.default_rng(42)
    rejections = 0
    for r in range(60):
        quality = rng.normal(size=(8, 1)) + rng.normal(size=(8, 25))
        human = quality + rng.normal(size=quality.shape)
        a = quality + rng.normal(size=quality.shape)
        b = quality + rng.normal(size=quality.shape)
        c = compare_correlations(a, b, human, swap=swap, n_resamples=1, n_permutations=200, seed=r)
        rejections += c.p_value < 0.05
    assert rejections <= 9  # expected 3; P(X >= 10) under Binomial(60, 0.05) is about 0.001


def test_compare_validates_arguments():
    metric, human = _grid()
    with pytest.raises(ValueError, match="swap"):
        compare_correlations(metric, metric, human, swap="docs")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="n_permutations"):
        compare_correlations(metric, metric, human, n_permutations=0)
    with pytest.raises(ValueError, match="same shape"):
        compare_correlations(metric, metric[:, :5], human)
