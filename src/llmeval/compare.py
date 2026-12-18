"""Compare two runs sample by sample.

Means are recomputed over the samples both runs scored, so a run that was
cut short or used a different subset doesn't get compared on different
questions. Per-sample wins, losses and ties show whether a change in the
mean comes from many small moves or a few big ones.

The comparison also says when the runs are not like-for-like: different
dataset contents, different configs apart from the model, or different code.
These are point estimates only. Bootstrap confidence intervals and a paired
significance test come with the statistics module (ROADMAP day 8).
"""

from __future__ import annotations

from statistics import mean

from pydantic import BaseModel, Field

from .experiment import RunRecord

TIE_TOLERANCE = 1e-9


class MetricDelta(BaseModel):
    metric: str
    mean_a: float
    mean_b: float
    delta: float  # b - a
    wins: int  # samples where b scored higher
    losses: int
    ties: int


class Comparison(BaseModel):
    run_a: str
    run_b: str
    model_a: str
    model_b: str
    n_paired: int
    only_in_a: list[str] = Field(default_factory=list)
    only_in_b: list[str] = Field(default_factory=list)
    metrics: list[MetricDelta] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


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


def compare_runs(a: RunRecord, b: RunRecord) -> Comparison:
    """Compare run `b` against baseline `a`. Positive delta means `b` scored higher."""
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
        deltas.append(MetricDelta(
            metric=name, mean_a=mean(sa), mean_b=mean(sb), delta=mean(sb) - mean(sa),
            wins=sum(d > TIE_TOLERANCE for d in diff),
            losses=sum(d < -TIE_TOLERANCE for d in diff),
            ties=sum(abs(d) <= TIE_TOLERANCE for d in diff),
        ))
    return Comparison(
        run_a=ma.run_id, run_b=mb.run_id, model_a=ma.model_name, model_b=mb.model_name,
        n_paired=len(common), only_in_a=only_a, only_in_b=only_b, metrics=deltas, warnings=warnings,
    )


def format_comparison(c: Comparison) -> str:
    lines = [
        f"A: {c.run_a}  ({c.model_a})",
        f"B: {c.run_b}  ({c.model_b})",
        f"paired samples: {c.n_paired}",
        "",
    ]
    if c.metrics:
        header = f"{'metric':<24}{'A':>9}{'B':>9}{'B - A':>10}{'B wins':>8}{'A wins':>8}{'ties':>6}"
        lines += [header, "-" * len(header)]
        for m in c.metrics:
            lines.append(f"{m.metric:<24}{m.mean_a:>9.4f}{m.mean_b:>9.4f}{m.delta:>+10.4f}"
                         f"{m.wins:>8}{m.losses:>8}{m.ties:>6}")
    for w in c.warnings:
        lines.append(f"warning: {w}")
    return "\n".join(lines)
