"""Turn a saved run (and optionally a baseline) into report data.

The report answers the questions that come after "what was the average?":

- How sure are we? Every aggregate gets a CI (Wilson for 0/1 metrics, else bootstrap).
- Where does the model fail? Per-slice means for each metadata tag, each slice
  tested against the rest of the run with a permutation test, Holm-adjusted
  across every slice test in the report so a 30-slice report doesn't produce
  "significant" slices by chance.
- What do the failures look like? The lowest-scoring samples per metric, with
  the judge's rationale or the claim-by-claim faithfulness verdicts.
- What changed? With a baseline: the paired comparison from `compare_runs` and
  the samples that dropped the most.

`build_report` returns a pydantic model; `render_html` turns it into one HTML
file, and `Report.model_dump_json()` gives the same content as JSON.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from statistics import mean
from typing import Any

from pydantic import BaseModel, Field

from .. import __version__
from ..compare import Comparison, compare_runs
from ..experiment import RunRecord
from ..manifest import RunManifest
from ..stats import Interval, bootstrap_ci, holm_adjust, is_binary, two_sample_permutation_test, wilson_ci
from ..usage import RunStats

log = logging.getLogger(__name__)

MISSING_LEVEL = "(missing)"
# Below this many samples a slice's CI is wide and its test has little power; the report says so.
SMALL_SLICE = 30


class ReportError(ValueError):
    """The report can't be built as asked (unknown slice key, bad option)."""


class MetricSummary(BaseModel):
    """A metric's mean over the run with its confidence interval."""

    name: str
    mean: float
    ci: Interval | None = None
    binary: bool = False  # all scores are 0 or 1


class SliceMetric(BaseModel):
    """One metric within one slice level, tested against the rest of the run."""

    metric: str
    mean: float
    ci: Interval | None = None
    diff_vs_rest: float | None = None  # slice mean minus the mean of all other samples
    p_value: float | None = None  # two-sided permutation test, slice vs rest
    p_value_holm: float | None = None  # adjusted across every slice test in the report


class SliceLevel(BaseModel):
    """One value of a slice key (for example op=add) and its metrics."""

    level: str
    n: int
    n_errors: int
    metrics: list[SliceMetric]


class SliceGroup(BaseModel):
    """All levels of one slice key."""

    key: str
    levels: list[SliceLevel]


class SampleView(BaseModel):
    """One sample as the report shows it, with the baseline's version when there is one."""

    sample_id: str
    input: str
    output: str
    references: list[str]
    scores: dict[str, float]
    metadata: dict[str, Any] = Field(default_factory=dict)
    details: dict[str, dict[str, Any]] = Field(default_factory=dict)
    error: str | None = None
    latency_s: float = 0.0
    baseline_output: str | None = None
    baseline_scores: dict[str, float] | None = None


class RankedSamples(BaseModel):
    """Sample ids for one metric, worst first (lowest score, or biggest drop vs the baseline)."""

    metric: str
    sample_ids: list[str]
    values: list[float]  # the score, or the change in score, for each id
    n_tied: int = 0  # samples sharing the last listed value, so the cut-off is arbitrary among them


class Report(BaseModel):
    """Everything the HTML report shows, as data. `render_html` turns it into a page; `--json` writes it as is."""

    title: str
    llmeval_version: str
    manifest: RunManifest
    model_name: str
    dataset_name: str
    n_samples: int
    n_errors: int
    confidence: float
    metrics: list[MetricSummary]
    stats: RunStats | None = None
    slices: list[SliceGroup] = Field(default_factory=list)
    worst: list[RankedSamples] = Field(default_factory=list)
    comparison: Comparison | None = None
    regressions: list[RankedSamples] = Field(default_factory=list)
    samples: list[SampleView] = Field(default_factory=list)  # every sample, in run order
    notes: list[str] = Field(default_factory=list)


def build_report(
    record: RunRecord,
    *,
    baseline: RunRecord | None = None,
    slice_by: Sequence[str] | None = None,
    max_levels: int = 12,
    worst_k: int = 5,
    confidence: float = 0.95,
    n_resamples: int = 2000,
    n_permutations: int = 10_000,
    seed: int = 0,
    title: str | None = None,
) -> Report:
    """Collect everything the report shows.

    `slice_by` names metadata keys to break results down by; None picks them
    automatically (scalar keys with 2 to `max_levels` distinct values, where
    not every sample has its own value). The same arguments always give the
    same report.
    """
    if worst_k < 0:
        raise ReportError("worst_k must be >= 0")
    if max_levels < 2:
        raise ReportError("max_levels must be at least 2")
    res = record.result
    names = list(res.aggregates)
    notes: list[str] = []

    metrics = [_summarize(name, [s.scores[name] for s in res.samples], confidence, n_resamples, seed)
               for name in names]
    if len(res.samples) < 2:
        notes.append("fewer than 2 samples: no confidence intervals")

    keys = list(slice_by) if slice_by is not None else auto_slice_keys(record, max_levels)
    slices = _slice_groups(record, keys, names, confidence, n_resamples, n_permutations, seed, notes)

    by_id_base = {s.sample_id: s for s in baseline.result.samples} if baseline is not None else {}
    samples = [
        SampleView(
            sample_id=s.sample_id, input=s.input, output=s.output, references=s.references, scores=s.scores,
            metadata=s.metadata, details=s.details, error=s.error, latency_s=s.latency_s,
            baseline_output=by_id_base[s.sample_id].output if s.sample_id in by_id_base else None,
            baseline_scores=by_id_base[s.sample_id].scores if s.sample_id in by_id_base else None,
        )
        for s in res.samples
    ]
    worst = [_rank(name, [(s.sample_id, s.scores[name]) for s in res.samples], worst_k) for name in names]

    comparison = None
    regressions: list[RankedSamples] = []
    if baseline is not None:
        comparison = compare_runs(baseline, record, confidence=confidence, n_resamples=n_resamples,
                                  n_permutations=n_permutations, seed=seed)
        for d in comparison.metrics:
            drops = [(v.sample_id, v.scores[d.metric] - v.baseline_scores[d.metric]) for v in samples
                     if v.baseline_scores is not None and d.metric in v.baseline_scores]
            drops = [(sid, delta) for sid, delta in drops if delta < 0]
            regressions.append(_rank(d.metric, drops, worst_k))

    if res.n_errors:
        notes.append(f"{res.n_errors} sample(s) failed and were scored 0 on every metric")
    return Report(
        title=title or f"{record.manifest.run_name}: {res.model_name}",
        llmeval_version=__version__,
        manifest=record.manifest,
        model_name=res.model_name,
        dataset_name=res.dataset_name,
        n_samples=len(res.samples),
        n_errors=res.n_errors,
        confidence=confidence,
        metrics=metrics,
        stats=res.stats,
        slices=slices,
        worst=worst,
        comparison=comparison,
        regressions=regressions,
        samples=samples,
        notes=notes,
    )


def auto_slice_keys(record: RunRecord, max_levels: int = 12) -> list[str]:
    """Metadata keys worth slicing by: scalar values, 2..max_levels levels, not one level per sample."""
    samples = record.result.samples
    keys: dict[str, None] = {}
    for s in samples:
        for k in s.metadata:
            keys.setdefault(k, None)
    chosen = []
    for k in keys:
        values = [s.metadata.get(k) for s in samples]
        if not all(v is None or isinstance(v, str | int | float | bool) for v in values):
            continue  # lists and objects have no natural levels
        levels = {_level(v) for v in values}
        if 2 <= len(levels) <= max_levels and len(levels) < len(samples):
            chosen.append(k)
    return chosen


def _level(value: Any) -> str:
    if value is None:
        return MISSING_LEVEL
    if isinstance(value, bool):  # before int: True is an int
        return str(value).lower()
    return str(value)


def _interval(scores: Sequence[float], confidence: float, n_resamples: int, seed: int) -> Interval | None:
    if len(scores) < 2:
        return None
    if is_binary(scores):
        return wilson_ci(int(sum(scores)), len(scores), confidence=confidence)
    return bootstrap_ci(scores, confidence=confidence, n_resamples=n_resamples, seed=seed)


def _summarize(name: str, scores: list[float], confidence: float, n_resamples: int, seed: int) -> MetricSummary:
    return MetricSummary(name=name, mean=mean(scores) if scores else 0.0, binary=bool(scores) and is_binary(scores),
                         ci=_interval(scores, confidence, n_resamples, seed))


def _slice_groups(record: RunRecord, keys: Sequence[str], names: Sequence[str], confidence: float,
                  n_resamples: int, n_permutations: int, seed: int, notes: list[str]) -> list[SliceGroup]:
    samples = record.result.samples
    present = {k for s in samples for k in s.metadata}
    unknown = [k for k in keys if k not in present]
    if unknown:
        raise ReportError(f"no sample has metadata key(s) {unknown}; available: {sorted(present) or 'none'}")

    groups: list[SliceGroup] = []
    tested: list[SliceMetric] = []
    for key in keys:
        by_level: dict[str, list[int]] = {}
        for i, s in enumerate(samples):
            by_level.setdefault(_level(s.metadata.get(key)), []).append(i)
        levels = []
        # With two levels, "a vs rest" and "b vs rest" are the same test; run it once so Holm counts it once.
        mirror: dict[str, SliceMetric] = {}
        for level in sorted(by_level, key=lambda lv: (-len(by_level[lv]), lv)):
            idx = by_level[level]
            in_slice = set(idx)
            rest = [i for i in range(len(samples)) if i not in in_slice]
            slice_metrics = []
            for name in names:
                x = [samples[i].scores[name] for i in idx]
                y = [samples[i].scores[name] for i in rest]
                sm = SliceMetric(metric=name, mean=mean(x), ci=_interval(x, confidence, n_resamples, seed))
                if y:
                    sm.diff_vs_rest = mean(x) - mean(y)
                if len(x) >= 2 and len(y) >= 2:
                    if len(by_level) == 2 and name in mirror:
                        sm.p_value = mirror[name].p_value  # same test, other sign; adjusted below
                    else:
                        sm.p_value = two_sample_permutation_test(x, y, n_resamples=n_permutations,
                                                                 seed=seed).p_value
                        mirror[name] = sm
                        tested.append(sm)
                slice_metrics.append(sm)
            levels.append(SliceLevel(level=level, n=len(idx), n_errors=sum(samples[i].error is not None for i in idx),
                                     metrics=slice_metrics))
        groups.append(SliceGroup(key=key, levels=levels))
        if any(lv.n < SMALL_SLICE for lv in levels):
            notes.append(f"slice key {key!r} has levels with fewer than {SMALL_SLICE} samples; "
                         "their intervals are wide and the slice tests have little power")

    if tested:
        for sm, adj in zip(tested, holm_adjust([sm.p_value for sm in tested]), strict=True):  # type: ignore[misc]
            sm.p_value_holm = adj
        # copy the adjusted value to the mirrored half of each two-level key
        for g in groups:
            if len(g.levels) == 2:
                first, second = g.levels
                for a, b in zip(first.metrics, second.metrics, strict=True):
                    if a.p_value_holm is not None:
                        b.p_value_holm = a.p_value_holm
        notes.append(f"{len(tested)} slice-vs-rest tests; p-values are Holm-adjusted across all of them")
    return groups


def _rank(metric: str, items: list[tuple[str, float]], k: int) -> RankedSamples:
    """The k lowest values, ties kept in run order; n_tied counts all samples sharing the k-th value."""
    ordered = sorted(enumerate(items), key=lambda t: (t[1][1], t[0]))
    top = [item for _, item in ordered[:k]]
    n_tied = 0
    if top:
        cutoff = top[-1][1]
        n_tied = sum(1 for _, v in items if v == cutoff)
    return RankedSamples(metric=metric, sample_ids=[sid for sid, _ in top], values=[v for _, v in top],
                         n_tied=n_tied)
