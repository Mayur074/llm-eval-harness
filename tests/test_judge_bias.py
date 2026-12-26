"""Tests for order_effect (position bias from randomized single-order data) and fixed_effects_slope."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from llmeval.judges import order_effect
from llmeval.stats import fixed_effects_slope
from llmeval.stats.distributions import t_ppf


def _judged(n: int, bias: float, rng: np.random.Generator, quality: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    """Simulated 0/1 verdicts: the target wins with prob quality, plus `bias` when shown first (not real data)."""
    first = rng.random(n) < 0.5
    p = np.clip(quality + np.where(first, bias / 2, -bias / 2), 0, 1)
    return (rng.random(n) < p).astype(float), first


# ---------- order_effect ----------

def test_recovers_planted_position_effect():
    rng = np.random.default_rng(1)
    s, first = _judged(4000, 0.2, rng)
    res = order_effect(s, first, n_permutations=2000, n_resamples=1000, seed=0)
    assert res.ci.contains(0.2)
    assert res.ci.low > 0.1
    assert res.p_value < 0.001
    assert res.n == 4000 and res.n_strata == 1 and res.n_strata_skipped == 0
    assert res.mean_when_first - res.mean_when_second == pytest.approx(res.effect)


def test_no_effect_gives_calibrated_p_values():
    rng = np.random.default_rng(2)
    rejections = 0
    reps = 200
    for i in range(reps):
        s, first = _judged(120, 0.0, rng)
        rejections += order_effect(s, first, n_permutations=500, n_resamples=10, seed=i).p_value < 0.05
    # Binomial(200, 0.05): mean 10, sd about 3.1. A wrong null distribution would miss by far more.
    assert 2 <= rejections <= 20


def test_strata_remove_confounding_from_unbalanced_assignment():
    # No position effect at all, but the strong stratum was mostly shown first and the weak one mostly second.
    rng = np.random.default_rng(3)
    n = 2000
    strong_first = rng.random(n) < 0.9
    weak_first = rng.random(n) < 0.1
    s = np.concatenate([(rng.random(n) < 0.9), (rng.random(n) < 0.1)]).astype(float)
    first = np.concatenate([strong_first, weak_first])
    strata = np.array(["strong"] * n + ["weak"] * n)
    pooled = order_effect(s, first, n_permutations=200, n_resamples=200)
    stratified = order_effect(s, first, strata=strata, n_permutations=2000, n_resamples=500)
    assert pooled.effect > 0.5  # the naive comparison mistakes stratum quality for position
    assert abs(stratified.effect) < 0.05
    assert stratified.ci.contains(0.0)
    assert stratified.p_value > 0.05
    assert stratified.n_strata == 2


def test_first_rate_matches_effect_under_exact_balance():
    s = np.array([1.0, 0.0, 1.0, 1.0, 0.5, 0.0, 1.0, 0.0])
    first = np.array([True, True, True, True, False, False, False, False])
    res = order_effect(s, first, n_permutations=100, n_resamples=100)
    assert res.effect == pytest.approx(0.75 - 0.375)
    assert res.first_rate == pytest.approx(0.5 + res.effect / 2)


def test_soft_scores_and_integer_labels_are_accepted():
    s = [0.9, 0.8, 0.7, 0.2, 0.3, 0.1]
    res = order_effect(s, [1, 1, 1, 0, 0, 0], n_permutations=1000, n_resamples=100)
    assert res.effect == pytest.approx(0.8 - 0.2)
    # Exact null distribution has C(6,3) = 20 splits, and this is the most extreme pair of them.
    assert res.p_value == pytest.approx(2 / 20, abs=0.03)


def test_one_order_strata_are_skipped_with_a_warning(caplog):
    s = np.array([1, 0, 1, 0, 1, 1], dtype=float)
    first = np.array([True, False, True, False, True, True])
    strata = np.array(["a", "a", "a", "a", "b", "b"])
    with caplog.at_level(logging.WARNING):
        res = order_effect(s, first, strata=strata, n_permutations=50, n_resamples=50)
    assert res.n_strata == 1 and res.n_strata_skipped == 1 and res.n == 4
    assert "only one order" in caplog.text


def _clustered(n_clusters: int, per_cluster: int, bias: float, rng: np.random.Generator):
    """One coin flip per cluster, shared by its rows, and a cluster-level quality (simulated, not real data)."""
    first_c = rng.random(n_clusters) < 0.5
    quality = rng.beta(0.5, 0.5, n_clusters)  # strongly varying difficulty, so rows in a cluster are alike
    cl = np.repeat(np.arange(n_clusters), per_cluster)
    first = first_c[cl]
    p = np.clip(quality[cl] + np.where(first, bias / 2, -bias / 2), 0, 1)
    strata = np.tile(np.arange(per_cluster), n_clusters)  # e.g. one stratum per model
    return (rng.random(cl.size) < p).astype(float), first, cl, strata


def test_cluster_randomized_design_needs_clusters_for_valid_p_values():
    rng = np.random.default_rng(9)
    naive = clustered = 0
    reps = 150
    for i in range(reps):
        s, first, cl, strata = _clustered(40, 10, 0.0, rng)
        naive += order_effect(s, first, strata=strata, n_permutations=300, n_resamples=10, seed=i).p_value < 0.05
        clustered += order_effect(s, first, strata=strata, clusters=cl, n_permutations=300, n_resamples=10,
                                  seed=i).p_value < 0.05
    assert naive / reps > 0.25  # treating 400 rows as 400 coin flips when there were 40
    assert clustered / reps < 0.1


def test_clustered_effect_and_interval():
    rng = np.random.default_rng(10)
    s, first, cl, strata = _clustered(400, 10, 0.2, rng)
    res = order_effect(s, first, strata=strata, clusters=cl, n_permutations=1000, n_resamples=500)
    row_level = order_effect(s, first, strata=strata, n_permutations=10, n_resamples=500)
    assert res.ci.contains(0.2) and res.p_value < 0.01
    assert res.n_units == 400 and res.n == 4000 and res.n_strata == 10
    assert res.effect == pytest.approx(row_level.effect)  # clusters change the uncertainty, not the estimate
    assert res.ci.width > 1.5 * row_level.ci.width


def test_order_must_be_constant_within_a_cluster():
    with pytest.raises(ValueError, match="varies within a cluster"):
        order_effect([0.2, 0.4, 0.6, 0.8], [True, False, True, False], clusters=[1, 1, 2, 2])


def test_raises_when_no_stratum_has_both_orders():
    with pytest.raises(ValueError, match="not estimable"):
        order_effect([1.0, 0.0], [True, True])


@pytest.mark.parametrize("scores, first, match", [
    ([0.5, 1.2], [True, False], r"\[0, 1\]"),
    ([0.5, float("nan")], [True, False], r"\[0, 1\]"),
    ([0.5, 0.2, 0.1], [True, False], "same length"),
    ([0.5, 0.2], [2, 0], "boolean"),
])
def test_rejects_bad_input(scores, first, match):
    with pytest.raises(ValueError, match=match):
        order_effect(scores, first)


def test_rejects_bad_strata_and_counts():
    with pytest.raises(ValueError, match="strata"):
        order_effect([0.1, 0.9], [True, False], strata=["a"])
    with pytest.raises(ValueError, match="clusters"):
        order_effect([0.1, 0.9], [True, False], clusters=[1, 2, 3])
    with pytest.raises(ValueError, match="positive"):
        order_effect([0.1, 0.9], [True, False], n_permutations=0)


def test_seeded_results_are_reproducible():
    rng = np.random.default_rng(4)
    s, first = _judged(300, 0.1, rng)
    a = order_effect(s, first, n_permutations=300, n_resamples=300, seed=7)
    b = order_effect(s, first, n_permutations=300, n_resamples=300, seed=7)
    assert a == b


# ---------- fixed_effects_slope ----------

def _dummy_ols(y, x, *factors):
    cols = [x, np.ones_like(x)]
    for f in factors:
        levels = np.unique(f)
        cols += [(f == lv).astype(float) for lv in levels[1:]]
    design = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(design, y, rcond=None)
    return beta[0], y - design @ beta


def test_no_factors_equals_plain_ols():
    rng = np.random.default_rng(5)
    x = rng.normal(size=50)
    y = 2.0 + 0.7 * x + rng.normal(size=50)
    res = fixed_effects_slope(y, x)
    assert res.slope == pytest.approx(np.polyfit(x, y, 1)[0])
    assert res.n_clusters == 50 and res.n_factors == 0


def test_two_unbalanced_factors_match_dummy_regression():
    rng = np.random.default_rng(6)
    n = 400
    a = rng.integers(0, 7, n)
    b = rng.integers(0, 30, n)
    x = rng.normal(size=n) + 0.5 * a - 0.1 * b
    y = 0.3 * x + a * 0.2 + np.sin(b) + rng.normal(size=n)
    res = fixed_effects_slope(y, x, factors=[a, b], clusters=b)
    slope, resid = _dummy_ols(y, x, a, b)
    assert res.slope == pytest.approx(slope, abs=1e-8)
    assert res.iterations > 1

    # CR1 standard error computed from the full dummy design, by Frisch-Waugh the same sandwich.
    design = np.column_stack([np.ones(n)] + [(a == lv).astype(float) for lv in np.unique(a)[1:]]
                             + [(b == lv).astype(float) for lv in np.unique(b)[1:]])
    coef, *_ = np.linalg.lstsq(design, x, rcond=None)
    x_res = x - design @ coef
    g = len(np.unique(b))
    scores = np.array([np.sum((x_res * resid)[b == lv]) for lv in np.unique(b)])
    se = np.sqrt(scores @ scores / (x_res @ x_res) ** 2 * g / (g - 1))
    assert res.se == pytest.approx(se, rel=1e-6)
    assert res.n_clusters == g


def test_fixed_effects_remove_group_confounding():
    # Groups with high x also have high y for reasons unrelated to x; the within-group slope is 0.
    rng = np.random.default_rng(7)
    groups = np.repeat(np.arange(40), 20)
    level = rng.normal(size=40)[groups]
    x = level + 0.3 * rng.normal(size=groups.size)
    y = 2.0 * level + rng.normal(size=groups.size)
    raw = fixed_effects_slope(y, x, clusters=groups)
    within = fixed_effects_slope(y, x, factors=[groups], clusters=groups)
    assert raw.slope > 1.0
    assert within.low < 0.0 < within.high


def test_cluster_robust_test_is_calibrated_under_clustered_noise():
    # Shared noise within clusters, x varying within clusters too: an iid SE would over-reject.
    rng = np.random.default_rng(8)
    rejections = 0
    reps = 300
    for _ in range(reps):
        cl = np.repeat(np.arange(30), 15)
        x = rng.normal(size=30)[cl] + rng.normal(size=cl.size)
        y = 2.0 * rng.normal(size=30)[cl] + rng.normal(size=cl.size)
        rejections += fixed_effects_slope(y, x, clusters=cl).p_value < 0.05
    assert rejections / reps < 0.1


def test_unidentified_slope_raises():
    groups = np.repeat([0, 1, 2], 4)
    x = groups.astype(float)  # constant within every group
    y = np.arange(12, dtype=float)
    with pytest.raises(ValueError, match="not identified"):
        fixed_effects_slope(y, x, factors=[groups])


@pytest.mark.parametrize("y, x, kwargs, match", [
    ([1.0, 2.0], [1.0, 2.0], {}, "at least 3"),
    ([1.0, 2.0, np.nan], [1.0, 2.0, 3.0], {}, "finite"),
    ([1.0, 2.0, 3.0], [1.0, 2.0], {}, "same length"),
    ([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], {"clusters": [0, 0, 0]}, "2 clusters"),
    ([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], {"factors": [[0, 1]]}, "one label per row"),
    ([1.0, 2.0, 3.0], [1.0, 2.0, 4.0], {"confidence": 1.0}, "confidence"),
])
def test_slope_rejects_bad_input(y, x, kwargs, match):
    with pytest.raises(ValueError, match=match):
        fixed_effects_slope(y, x, **kwargs)


def test_exact_fit_has_zero_se():
    x = np.arange(10, dtype=float)
    res = fixed_effects_slope(3 * x + 1, x)
    assert res.slope == pytest.approx(3.0)
    assert res.se == pytest.approx(0.0, abs=1e-9)


def test_t_ppf_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    for df in (1, 2.5, 10, 804, 1e6):
        for q in (0.001, 0.025, 0.3, 0.5, 0.975, 0.9999):
            assert t_ppf(q, df) == pytest.approx(stats.t.ppf(q, df), rel=1e-7, abs=1e-9)
    with pytest.raises(ValueError):
        t_ppf(1.0, 5)
