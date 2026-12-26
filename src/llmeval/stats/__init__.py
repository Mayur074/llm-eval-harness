"""Confidence intervals, paired significance tests and power analysis for eval results.

Only numpy is required. `correlation` covers meta-evaluation (does a metric agree with
human ratings?). Every function takes plain arrays, so the module works on
any scores, not just harness runs (the multi-agent and fine-tuning projects, and
the forecasting project's Diebold-Mariano test, use it directly).
"""

from .bootstrap import Interval, bootstrap_ci, bootstrap_stat, resample_indices
from .correlation import (
    CorrelationComparison,
    MetaCorrelation,
    compare_correlations,
    correlate,
    level_correlation,
    meta_correlation,
    rankdata,
)
from .forecast import diebold_mariano
from .paired import SignificanceResult, holm_adjust, paired_bootstrap_ci, paired_differences, paired_permutation_test
from .power import PowerRow, ci_halfwidth, mde_table, minimum_detectable_effect, required_sample_size
from .proportion import is_binary, wilson_ci
from .regression import SlopeResult, fixed_effects_slope
from .resampled import ResampledMDE, ResampledPower, resampled_mde, resampled_power, resampled_power_curve
from .summary import metric_intervals
from .twosample import two_sample_permutation_test

__all__ = [
    "CorrelationComparison",
    "Interval",
    "MetaCorrelation",
    "PowerRow",
    "ResampledMDE",
    "ResampledPower",
    "SignificanceResult",
    "SlopeResult",
    "bootstrap_ci",
    "bootstrap_stat",
    "ci_halfwidth",
    "compare_correlations",
    "correlate",
    "diebold_mariano",
    "fixed_effects_slope",
    "holm_adjust",
    "is_binary",
    "level_correlation",
    "mde_table",
    "meta_correlation",
    "metric_intervals",
    "minimum_detectable_effect",
    "paired_bootstrap_ci",
    "paired_differences",
    "paired_permutation_test",
    "rankdata",
    "required_sample_size",
    "resample_indices",
    "resampled_mde",
    "resampled_power",
    "resampled_power_curve",
    "two_sample_permutation_test",
    "wilson_ci",
]
