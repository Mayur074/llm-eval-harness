"""Compare two runs sample by sample.

Means are recomputed over the samples both runs scored, so a run that was
cut short or used a different subset doesn't get compared on different
questions. Per-sample wins, losses and ties show whether a change in the
mean comes from many small moves or a few big ones.

The comparison also says when the runs are not like-for-like: different
dataset contents, different configs apart from the model, or different code.
Each metric gets a paired bootstrap CI on the mean difference and a paired
sign-flip permutation test. p-values are also Holm-adjusted across the metrics
of the comparison, since testing five metrics at 0.05 gives roughly a 23% chance
of at least one false positive.
"""

from __future__ import annotations

import logging
from statistics import mean, stdev

from pydantic import BaseModel, Field

from .experiment import RunRecord
from .stats import (
    Interval,
    PowerRow,
    holm_adjust,
    mde_table,
    paired_bootstrap_ci,
    paired_permutation_test,
    resampled_mde,
)

TIE_TOLERANCE = 1e-9
# Below this many paired samples the bootstrap CI undercovers noticeably (see the calibration check).
SMALL_SAMPLE = 30

log = logging.getLogger(__name__)


class MetricDelta(BaseModel):
    metric: str
    mean_a: float
    mean_b: float
    delta: float  # b - a
    wins: int  # samples where b scored higher
    losses: int
    ties: int
    ci: Interval | None = None  # CI on delta; None with fewer than 2 paired samples
    p_value: float | None = None  # paired permutation test, two-sided
    p_value_holm: float | None = None  # adjusted across the metrics of this comparison

    @property
    def significant(self) -> bool:
        """True when the Holm-adjusted p-value is below 1 - CI confidence (0.05 by default)."""
        if self.p_value_holm is None or self.ci is None:
            return False
        return self.p_value_holm < 1.0 - self.ci.confidence


class Comparison(BaseModel):
    """Paired comparison of run B against baseline run A, per metric, on the samples both runs share."""

    run_a: str
    run_b: str
    model_a: str
    model_b: str
    n_paired: int
    only_in_a: list[str] = Field(default_factory=list)
    only_in_b: list[str] = Field(default_factory=list)
    metrics: list[MetricDelta] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    confidence: float = 0.95
    seed: int = 0


def _config_differences(a: RunRecord, b: RunRecord) -> list[str]:
    """Top-level config sections that differ, ignoring the model and bookkeeping fields."""
    skip = {"name", "description", "model", "output_dir", "template_file", "concurrency"}
    da = a.config.model_dump(mode="json")
    db = b.config.model_dump(mode="json")
    diffs = [k for k in da if k not in skip and da[k] != db.get(k)]
    # The dataset path may legitimately differ between machines; the content hash is checked separately.
    if "dataset" in diffs:
        ds_a = {k: v for k, v in da["dataset"].items() if k != "path"}
        ds_b = {k: v for k, v in db["dataset"].items() if k != "path"}
        if ds_a == ds_b:
            diffs.remove("dataset")
    return diffs


def compare_runs(a: RunRecord, b: RunRecord, *, confidence: float = 0.95, n_resamples: int = 2000,
                 n_permutations: int = 10_000, seed: int = 0) -> Comparison:
    """Compare run `b` against baseline `a`. Positive delta means `b` scored higher.

    `n_resamples` bootstrap draws give the CI on each delta; `n_permutations` sign flips
    give the p-value (exact enumeration is used instead when at most 16 samples differ).
    The same `seed` gives the same intervals and p-values.
    """
    warnings: list[str] = []
    ma, mb = a.manifest, b.manifest
    if ma.dataset.sha256 != mb.dataset.sha256:
        warnings.append("dataset files differ (sha256 mismatch); scores may not be comparable")
    if diffs := _config_differences(a, b):
        warnings.append(f"configs differ in more than the model: {', '.join(diffs)}")
    if ma.git.commit and mb.git.commit and ma.git.commit != mb.git.commit:
        warnings.append(f"runs come from different commits ({ma.git.commit[:8]} vs {mb.git.commit[:8]})")
    for m in (ma, mb):
        if m.git.dirty:
            warnings.append(f"{m.run_id} was run with uncommitted changes")

    by_id_a = {s.sample_id: s for s in a.result.samples}
    by_id_b = {s.sample_id: s for s in b.result.samples}
    common = [sid for sid in by_id_a if sid in by_id_b]  # baseline order
    only_a = sorted(set(by_id_a) - set(by_id_b))
    only_b = sorted(set(by_id_b) - set(by_id_a))
    if only_a or only_b:
        warnings.append(f"sample sets differ: {len(common)} shared, {len(only_a)} only in A, "
                        f"{len(only_b)} only in B; compared on shared samples only")
    if not common:
        warnings.append("no shared samples, nothing to compare")

    names_a, names_b = set(a.result.aggregates), set(b.result.aggregates)
    if names_a != names_b:
        warnings.append(f"metrics only in one run are skipped: {sorted(names_a ^ names_b)}")

    deltas: list[MetricDelta] = []
    for name in sorted(names_a & names_b) if common else []:
        sa = [by_id_a[sid].scores[name] for sid in common]
        sb = [by_id_b[sid].scores[name] for sid in common]
        diff = [y - x for x, y in zip(sa, sb, strict=True)]
        ci = p = None
        if len(common) >= 2:
            ci = paired_bootstrap_ci(sa, sb, confidence=confidence, n_resamples=n_resamples, seed=seed)
            p = paired_permutation_test(sa, sb, n_resamples=n_permutations, seed=seed).p_value
        deltas.append(MetricDelta(
            metric=name, mean_a=mean(sa), mean_b=mean(sb), delta=mean(sb) - mean(sa),
            wins=sum(d > TIE_TOLERANCE for d in diff),
            losses=sum(d < -TIE_TOLERANCE for d in diff),
            ties=sum(abs(d) <= TIE_TOLERANCE for d in diff),
            ci=ci, p_value=p,
        ))
    tested = [m for m in deltas if m.p_value is not None]
    for m, adj in zip(tested, holm_adjust([m.p_value for m in tested]), strict=True):  # type: ignore[misc]
        m.p_value_holm = adj
    return Comparison(
        run_a=ma.run_id, run_b=mb.run_id, model_a=ma.model_name, model_b=mb.model_name,
        n_paired=len(common), only_in_a=only_a, only_in_b=only_b, metrics=deltas, warnings=warnings,
        confidence=confidence, seed=seed,
    )


def format_comparison(c: Comparison) -> str:
    lines = [
        f"A: {c.run_a}  ({c.model_a})",
        f"B: {c.run_b}  ({c.model_b})",
        f"paired samples: {c.n_paired}",
        "",
    ]
    if c.metrics:
        ci_label = f"{c.confidence:.0%} CI"
        header = (f"{'metric':<24}{'A':>9}{'B':>9}{'B - A':>10}{ci_label:>22}{'p':>8}{'p (Holm)':>10}"
                  f"{'B wins':>8}{'A wins':>8}{'ties':>6}")
        lines += [header, "-" * len(header)]
        for m in c.metrics:
            ci = f"[{m.ci.low:+.4f}, {m.ci.high:+.4f}]" if m.ci else "n/a"
            p = f"{m.p_value:.4f}" if m.p_value is not None else "n/a"
            p_holm = f"{m.p_value_holm:.4f}" if m.p_value_holm is not None else "n/a"
            mark = " *" if m.significant else ""
            lines.append(f"{m.metric:<24}{m.mean_a:>9.4f}{m.mean_b:>9.4f}{m.delta:>+10.4f}{ci:>22}{p:>8}"
                         f"{p_holm:>10}{m.wins:>8}{m.losses:>8}{m.ties:>6}{mark}")
        if any(m.significant for m in c.metrics):
            lines.append(f"* Holm-adjusted p < {1 - c.confidence:.2f}")
        if c.n_paired < SMALL_SAMPLE:
            lines.append(f"note: only {c.n_paired} paired samples. The bootstrap CI is too narrow at this size and "
                         "can exclude 0 when the exact test says otherwise; go by the p-value.")
    for w in c.warnings:
        lines.append(f"warning: {w}")
    return "\n".join(lines)


class MetricPower(BaseModel):
    metric: str
    sd: float  # sd of paired differences (two runs) or of scores (one run)
    rows: list[PowerRow]


class PowerAnalysis(BaseModel):
    """What a dataset of each size could detect, estimated from one or two pilot runs.

    With two runs, `sd` is the spread of per-sample differences and `mde` is the smallest
    true difference between the systems detected with the requested power. With one run,
    only `ci_halfwidth` is meaningful: how precisely that run's mean is pinned down.
    """

    run_a: str
    run_b: str | None
    n_pilot: int
    alpha: float
    power: float
    resample_trials: int = 0  # > 0: rows also carry a resampled MDE
    metrics: list[MetricPower]


def power_analysis(a: RunRecord, b: RunRecord | None, sizes: list[int], *, alpha: float = 0.05,
                   power: float = 0.8, resample_trials: int = 0, seed: int = 0) -> PowerAnalysis:
    """Minimum detectable effect and CI half-width per metric for each dataset size in `sizes`.

    With two runs and `resample_trials > 0`, each row also gets the MDE found by resampling
    the pilot's paired differences and running the sign-flip test (`stats.resampled_mde`),
    which does not assume the mean difference is normal.
    """
    if not sizes or any(n < 2 for n in sizes):
        raise ValueError("sizes must be a non-empty list of integers >= 2")
    if resample_trials < 0:
        raise ValueError("resample_trials must be >= 0")
    if resample_trials and b is None:
        raise ValueError("resampled power needs two runs")
    by_id_a = {s.sample_id: s for s in a.result.samples}
    if b is None:
        ids = list(by_id_a)
        names = sorted(a.result.aggregates)
    else:
        by_id_b = {s.sample_id: s for s in b.result.samples}
        ids = [sid for sid in by_id_a if sid in by_id_b]
        names = sorted(set(a.result.aggregates) & set(b.result.aggregates))
    if len(ids) < 2:
        raise ValueError(f"need at least 2 {'shared ' if b else ''}samples for a power analysis, got {len(ids)}")
    out = []
    for name in names:
        values = [by_id_a[sid].scores[name] for sid in ids]
        if b is not None:
            values = [by_id_b[sid].scores[name] - v for sid, v in zip(ids, values, strict=True)]
        rows = mde_table(values, sizes, alpha=alpha, power=power)
        if resample_trials and any(values):
            rows = [r.model_copy(update={"resampled_mde": _resampled_mde_or_none(
                        values, r.n, power=power, alpha=alpha, n_trials=resample_trials, seed=seed)})
                    for r in rows]
        out.append(MetricPower(metric=name, sd=stdev(values), rows=rows))
    return PowerAnalysis(run_a=a.manifest.run_id, run_b=b.manifest.run_id if b else None, n_pilot=len(ids),
                         alpha=alpha, power=power, resample_trials=resample_trials, metrics=out)


def _resampled_mde_or_none(values: list[float], n: int, *, power: float, alpha: float, n_trials: int,
                           seed: int) -> float | None:
    # Tilting (used for discrete metrics) cannot reach every effect: a pilot where B never
    # loses, or an n too small for any effect, has no resampled MDE. Show n/a, not a crash.
    try:
        return abs(resampled_mde(values, n, power=power, alpha=alpha, n_trials=n_trials, seed=seed).mde)
    except ValueError as e:
        log.info("no resampled MDE at n=%d: %s", n, e)
        return None


def format_power(p: PowerAnalysis) -> str:
    paired = p.run_b is not None
    resampled = paired and p.resample_trials > 0
    lines = [f"pilot: {p.run_a}" + (f" vs {p.run_b}" if paired else "") + f", {p.n_pilot} samples",
             f"alpha {p.alpha}, power {p.power}, normal approximation"
             + ("; sd is of per-sample differences (B - A)" if paired else "")]
    if resampled:
        lines.append(f"resampled MDE: sign-flip test on {p.resample_trials} datasets drawn from the pilot differences")
    lines.append("")
    sizes = [r.n for r in p.metrics[0].rows] if p.metrics else []
    if resampled:
        label = "MDE (normal) / MDE (resampled) / CI half-width at n ="
    else:
        label = "MDE / CI half-width at n =" if paired else "CI half-width at n ="
    width = 24 if resampled else 16
    header = f"{'metric':<24}{'sd':>8}  {label}"
    lines += [header, f"{'':<34}" + "".join(f"{n:>{width}}" for n in sizes)]
    for m in p.metrics:
        cells = (_power_cell(r, paired, resampled) for r in m.rows)
        lines.append(f"{m.metric:<24}{m.sd:>8.3f}  " + "".join(f"{c:>{width}}" for c in cells))
    return "\n".join(lines)


def _power_cell(r: PowerRow, paired: bool, resampled: bool) -> str:
    if not paired:
        return f"{r.ci_halfwidth:.3f}"
    if not resampled:
        return f"{r.mde:.3f} / {r.ci_halfwidth:.3f}"
    rs = "n/a" if r.resampled_mde is None else f"{r.resampled_mde:.3f}"
    return f"{r.mde:.3f} / {rs} / {r.ci_halfwidth:.3f}"
