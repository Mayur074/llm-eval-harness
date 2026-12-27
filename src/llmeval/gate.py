"""Regression gates: decide whether a candidate run may replace a baseline.

A gate compares a candidate run (a new prompt, model or code version) against a
saved baseline on the same samples, and passes or fails according to a policy
file. It is meant to run in CI, where a wrong answer is costly either way: a gate
that fails on noise trains people to ignore it, and a gate that never fails is
decoration. So every metric gets one of two explicit rules, and the output says
how large a drop the gate could have caught.

Rules, for a metric where higher is better and d = candidate - baseline per sample:

``no_significant_drop`` (default)
    Fail when the data show a drop larger than ``margin``: a one-sided paired
    sign-flip test of H0: mean(d) >= -margin against H1: mean(d) < -margin.
    Failing on *any* of k metrics is a union of k tests, so p-values are
    Holm-adjusted across the metrics that use this rule. The burden of proof is
    on "it got worse", so a small eval suite passes almost anything: the result
    reports the smallest drop it would detect with 80% power.

``non_inferior``
    Pass only when the data show the drop is smaller than ``margin``: a one-sided
    paired sign-flip test of H0: mean(d) <= -margin against H1: mean(d) > -margin
    must give p < alpha. The burden of proof is on "it did not get worse", so an
    underpowered suite fails. (The first version required the lower bound of a
    one-sided bootstrap CI to clear -margin; at n = 50 that passed a candidate
    whose true drop equalled the margin 11% of the time instead of 5%, because the
    bootstrap undercovers with few discordant pairs. The sign-flip test held 5%.)
    Passing requires *every* such metric to pass (an intersection-union test),
    which keeps the overall error rate at alpha without any multiplicity
    correction. ``margin`` must be positive: no finite
    sample can show a drop of exactly zero is ruled out.

Either rule can be combined with ``min_value``, a floor on the candidate's mean.
Run-level checks fail the gate before any statistics: different dataset files,
baseline samples missing from the candidate, more failed samples than allowed,
or a gated metric missing from either run.

The sign-flip test is used without assuming symmetric differences: for a test of
the mean it is asymptotically valid either way, and for 0/1 scores with margin 0
it is the exact one-sided McNemar test. The simulation in
``scripts/simulate_gate.py`` measures both rules' false-fail and detection rates.
"""

from __future__ import annotations

import logging
from pathlib import Path
from statistics import mean, stdev
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .experiment import RunRecord
from .stats import Interval, holm_adjust, minimum_detectable_effect, paired_bootstrap_ci, paired_permutation_test

log = logging.getLogger(__name__)

Rule = Literal["no_significant_drop", "non_inferior"]
GATE_POWER = 0.8  # power used for the "smallest detectable drop" in the report


class GatePolicyError(ValueError):
    """The gate policy file is missing, unreadable or invalid."""


class MetricGate(BaseModel):
    """How one metric is gated. All metrics in the harness are higher-is-better."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule: Rule | None = None  # None: the policy's default rule
    margin: float = Field(0.0, ge=0.0)  # allowed drop, in the metric's units
    min_value: float | None = None  # the candidate's mean must be at least this


class GatePolicy(BaseModel):
    """A gate policy, usually loaded from YAML:

        alpha: 0.05
        rule: no_significant_drop
        metrics:
          exact_match: {margin: 0.0}
          f1: {rule: non_inferior, margin: 0.03, min_value: 0.8}
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    alpha: float = Field(0.05, gt=0.0, lt=0.5)
    rule: Rule = "no_significant_drop"
    metrics: dict[str, MetricGate]
    require_same_dataset: bool = True  # fail if the dataset files' sha256 differ
    require_all_samples: bool = True  # fail if the candidate skipped baseline samples
    max_new_errors: int = Field(0, ge=0)  # candidate errors minus baseline errors allowed
    n_resamples: int = Field(4000, ge=100)  # bootstrap draws for the reported CI
    n_permutations: int = Field(20_000, ge=100)  # sign flips when the exact test is too large
    seed: int = 0

    @field_validator("metrics", mode="before")
    @classmethod
    def _allow_null_entries(cls, v: object) -> object:
        # `exact_match:` with nothing after it in YAML means "gate it with the defaults".
        if isinstance(v, dict):
            return {k: ({} if g is None else g) for k, g in v.items()}
        return v

    @model_validator(mode="after")
    def _check_rules(self) -> GatePolicy:
        if not self.metrics:
            raise ValueError("metrics must name at least one metric to gate")
        for name, g in self.metrics.items():
            if self.rule_for(name) == "non_inferior" and g.margin <= 0:
                raise ValueError(f"metric {name!r}: non_inferior needs a positive margin "
                                 "(a drop of exactly 0 can never be ruled out from a finite sample)")
        return self

    def rule_for(self, metric: str) -> Rule:
        return self.metrics[metric].rule or self.rule


def load_policy(path: str | Path) -> GatePolicy:
    """Read and validate a gate policy YAML file. Unknown keys are errors, so a typo can't disable a rule."""
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise GatePolicyError(f"cannot read gate policy {path}: {e.strerror or e}") from None
    except yaml.YAMLError as e:
        raise GatePolicyError(f"{path} is not valid YAML: {e}") from None
    if not isinstance(raw, dict):
        raise GatePolicyError(f"{path}: expected a mapping at the top level")
    try:
        return GatePolicy.model_validate(raw)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(str(p) for p in err['loc']) or 'policy'}: {err['msg']}"
                             for err in e.errors())
        raise GatePolicyError(f"{path}: {problems}") from None


class MetricCheck(BaseModel):
    metric: str
    rule: Rule
    margin: float
    n: int  # paired samples
    mean_baseline: float
    mean_candidate: float
    delta: float  # candidate - baseline
    p_value: float | None = None  # one-sided, against -margin; direction depends on the rule
    p_value_holm: float | None = None  # no_significant_drop only; non_inferior needs no adjustment
    ci: Interval | None = None  # two-sided at 1 - 2 * alpha, so each bound is a one-sided (1 - alpha) bound
    # no_significant_drop: the true drop this suite detects with 80% power. None if no sample changed.
    detectable_drop: float | None = None
    # non_inferior: the smallest margin an unchanged system passes with 80% power, at this n and spread.
    passable_margin: float | None = None
    min_value: float | None = None
    candidate_aggregate: float  # the candidate's reported mean over all its samples
    passed: bool = True
    reasons: list[str] = Field(default_factory=list)


class GateResult(BaseModel):
    """Outcome of a gate: pass or fail, the per-metric checks, and run-level failures and warnings."""

    baseline: str
    candidate: str
    passed: bool
    alpha: float
    n_paired: int
    checks: list[MetricCheck] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)  # run-level reasons to fail
    warnings: list[str] = Field(default_factory=list)


def _run_level_checks(policy: GatePolicy, base: RunRecord, cand: RunRecord,
                      common: list[str], missing: list[str], extra: list[str]) -> tuple[list[str], list[str]]:
    failures: list[str] = []
    warnings: list[str] = []
    mb, mc = base.manifest, cand.manifest
    if mb.dataset.sha256 != mc.dataset.sha256:
        msg = "dataset files differ (sha256 mismatch)"
        (failures if policy.require_same_dataset else warnings).append(msg)
    if missing:
        shown = ", ".join(missing[:5]) + (" ..." if len(missing) > 5 else "")
        msg = f"{len(missing)} baseline sample(s) missing from the candidate: {shown}"
        (failures if policy.require_all_samples else warnings).append(msg)
    if extra:
        warnings.append(f"{len(extra)} candidate sample(s) not in the baseline are ignored")
    new_errors = cand.result.n_errors - base.result.n_errors
    if new_errors > policy.max_new_errors:
        failures.append(f"candidate has {cand.result.n_errors} failed sample(s), baseline {base.result.n_errors} "
                        f"(at most {policy.max_new_errors} more allowed)")
    for name in policy.metrics:
        absent = [label for label, rec in (("baseline", base), ("candidate", cand))
                  if name not in rec.result.aggregates]
        if absent:
            failures.append(f"gated metric {name!r} is missing from the {' and '.join(absent)} run")
    if len(common) < 2:
        failures.append(f"only {len(common)} shared sample(s); a gate needs at least 2")
    if mb.git.commit and mc.git.commit and mb.git.commit == mc.git.commit and mb.config_hash == mc.config_hash:
        warnings.append("baseline and candidate have the same commit and config; the gate compares a run with itself")
    if mc.git.dirty:
        warnings.append("the candidate was run with uncommitted changes")
    return failures, warnings


def _check_metric(policy: GatePolicy, name: str, sb: list[float], sc: list[float], cand_aggregate: float,
                  n_tested: int) -> MetricCheck:
    g = policy.metrics[name]
    rule = policy.rule_for(name)
    d = [c - b for b, c in zip(sb, sc, strict=True)]
    check = MetricCheck(metric=name, rule=rule, margin=g.margin, n=len(d), mean_baseline=mean(sb),
                        mean_candidate=mean(sc), delta=mean(sc) - mean(sb), min_value=g.min_value,
                        candidate_aggregate=cand_aggregate)
    check.ci = paired_bootstrap_ci(sb, sc, confidence=1.0 - 2.0 * policy.alpha, n_resamples=policy.n_resamples,
                                   seed=policy.seed)
    sd = stdev(d)
    if sd > 0:
        if rule == "no_significant_drop":
            # Holm's first step tests at alpha / k, so that is the level the smallest p-value must beat.
            check.detectable_drop = g.margin + minimum_detectable_effect(
                sd, len(d), alpha=policy.alpha / n_tested, power=GATE_POWER, alternative="less")
        else:
            check.passable_margin = minimum_detectable_effect(sd, len(d), alpha=policy.alpha, power=GATE_POWER,
                                                              alternative="less")
    # Shift by the margin so the null sits at mean 0. no_significant_drop tests H1: mean(d + margin) < 0;
    # non_inferior tests H1: mean(d + margin) > 0.
    shifted = [x + g.margin for x in d]
    alternative = "less" if rule == "no_significant_drop" else "greater"
    check.p_value = paired_permutation_test([0.0] * len(d), shifted, alternative=alternative,
                                            n_resamples=policy.n_permutations, seed=policy.seed).p_value
    if rule == "non_inferior" and check.p_value >= policy.alpha:
        check.passed = False
        check.reasons.append(f"cannot rule out a drop of {g.margin:g} or more: change {check.delta:+.4f}, "
                             f"one-sided p = {check.p_value:.4g} (needs < {policy.alpha:g})")
    if g.min_value is not None and cand_aggregate < g.min_value:
        check.passed = False
        check.reasons.append(f"candidate mean {cand_aggregate:.4f} is below the floor {g.min_value:g}")
    return check


def gate_scores(baseline: dict[str, list[float]], candidate: dict[str, list[float]], policy: GatePolicy, *,
                candidate_aggregates: dict[str, float] | None = None) -> list[MetricCheck]:
    """Apply the policy's metric rules to paired per-sample scores (metric name -> scores, same order).

    This is the statistical core of `gate_runs`, usable without saved runs, e.g. by a project
    that scores its outputs itself. Policy metrics found in either mapping are checked and must
    be in both; policy metrics in neither are skipped (`gate_runs` reports those as failures).
    `candidate_aggregates` is what `min_value` is compared to (default: the mean of the
    candidate's scores here). Holm's adjustment runs across the checked metrics
    that use ``no_significant_drop``.
    """
    names = [n for n in policy.metrics if n in baseline or n in candidate]
    for name in names:
        if name not in baseline or name not in candidate:
            raise ValueError(f"metric {name!r} must be in both baseline and candidate scores")
        if len(baseline[name]) != len(candidate[name]) or len(baseline[name]) < 2:
            raise ValueError(f"metric {name!r}: need the same number (at least 2) of paired scores, "
                             f"got {len(baseline[name])} and {len(candidate[name])}")
    n_tested = max(1, sum(policy.rule_for(n) == "no_significant_drop" for n in names))
    aggregates = candidate_aggregates or {}
    checks = [_check_metric(policy, name, list(baseline[name]), list(candidate[name]),
                            aggregates.get(name, mean(candidate[name])), n_tested) for name in names]
    tested = [c for c in checks if c.rule == "no_significant_drop"]
    for c, adj in zip(tested, holm_adjust([c.p_value for c in tested]), strict=True):  # type: ignore[misc]
        c.p_value_holm = adj
        if adj < policy.alpha:
            c.passed = False
            c.reasons.insert(0, f"significant drop beyond the margin {c.margin:g}: "
                                f"change {c.delta:+.4f}, one-sided p = {adj:.4g} after Holm")
    return checks


def gate_runs(baseline: RunRecord, candidate: RunRecord, policy: GatePolicy) -> GateResult:
    """Apply `policy` to `candidate` against `baseline`. Never raises on bad runs; it fails the gate instead."""
    by_id_b = {s.sample_id: s for s in baseline.result.samples}
    by_id_c = {s.sample_id: s for s in candidate.result.samples}
    common = [sid for sid in by_id_b if sid in by_id_c]
    missing = [sid for sid in by_id_b if sid not in by_id_c]
    extra = [sid for sid in by_id_c if sid not in by_id_b]
    failures, warnings = _run_level_checks(policy, baseline, candidate, common, missing, extra)

    gated = [name for name in policy.metrics
             if name in baseline.result.aggregates and name in candidate.result.aggregates]
    checks: list[MetricCheck] = []
    if len(common) >= 2:
        checks = gate_scores(
            {name: [by_id_b[sid].scores[name] for sid in common] for name in gated},
            {name: [by_id_c[sid].scores[name] for sid in common] for name in gated},
            policy,
            candidate_aggregates={name: candidate.result.aggregates[name] for name in gated},
        )
        for c in checks:
            if c.rule == "no_significant_drop" and c.passed and c.delta < -c.margin \
                    and c.detectable_drop is not None and -c.delta < c.detectable_drop:
                warnings.append(f"{c.metric} fell by {-c.delta:.4f}, more than the margin, but this suite can only "
                                f"reliably detect drops of {c.detectable_drop:.4f} or more")
        for c in checks:
            if c.passable_margin is not None and c.passable_margin > c.margin:
                warnings.append(f"{c.metric}: with this spread and {c.n} samples, an unchanged system passes a "
                                f"margin of {c.margin:g} less than 80% of the time (that needs about "
                                f"{c.passable_margin:.4f}); add samples or widen the margin")

    passed = not failures and all(c.passed for c in checks)
    log.info("gate %s: %s vs %s", "passed" if passed else "failed", candidate.manifest.run_id,
             baseline.manifest.run_id)
    return GateResult(baseline=baseline.manifest.run_id, candidate=candidate.manifest.run_id, passed=passed,
                      alpha=policy.alpha, n_paired=len(common), checks=checks, failures=failures, warnings=warnings)


POWER_NOTE = ("p: one-sided, Holm-adjusted for no_significant_drop (fail below alpha), unadjusted for non_inferior "
              "(pass below alpha). power: for no_significant_drop, the drop this suite detects with 80% power; for "
              "non_inferior, the margin an unchanged system passes with 80% power (normal approximation, n/a if "
              "nothing changed)")


def _shown_p(c: MetricCheck) -> float | None:
    return c.p_value_holm if c.rule == "no_significant_drop" else c.p_value


def _power_cell(c: MetricCheck) -> float | None:
    return c.detectable_drop if c.rule == "no_significant_drop" else c.passable_margin


def _fmt(x: float | None, spec: str = ".4f") -> str:
    return "n/a" if x is None else format(x, spec)


def format_gate(r: GateResult) -> str:
    lines = [f"gate {'PASSED' if r.passed else 'FAILED'}",
             f"baseline:  {r.baseline}", f"candidate: {r.candidate}",
             f"paired samples: {r.n_paired}, alpha {r.alpha}", ""]
    if r.checks:
        ci_label = f"{1 - 2 * r.alpha:.0%} CI"
        header = (f"{'metric':<22}{'rule':<21}{'margin':>7}{'base':>9}{'cand':>9}{'change':>9}"
                  f"{ci_label:>22}{'p':>10}{'power':>9}  result")
        lines += [header, "-" * len(header)]
        for c in r.checks:
            ci = f"[{c.ci.low:+.4f}, {c.ci.high:+.4f}]" if c.ci else "n/a"
            lines.append(f"{c.metric:<22}{c.rule:<21}{c.margin:>7g}{c.mean_baseline:>9.4f}{c.mean_candidate:>9.4f}"
                         f"{c.delta:>+9.4f}{ci:>22}{_fmt(_shown_p(c), '.4g'):>10}"
                         f"{_fmt(_power_cell(c), '.3f'):>9}  {'pass' if c.passed else 'FAIL'}")
        lines.append(POWER_NOTE)
    for c in r.checks:
        for reason in c.reasons:
            lines.append(f"FAIL {c.metric}: {reason}")
    for f in r.failures:
        lines.append(f"FAIL {f}")
    for w in r.warnings:
        lines.append(f"warning: {w}")
    return "\n".join(lines)


def format_gate_markdown(r: GateResult) -> str:
    """The gate result as GitHub-flavoured markdown, for $GITHUB_STEP_SUMMARY or a PR comment."""
    lines = [f"### Eval gate: {'passed' if r.passed else 'FAILED'}", "",
             f"Candidate `{r.candidate}` against baseline `{r.baseline}`, {r.n_paired} paired samples, "
             f"alpha {r.alpha}.", ""]
    if r.checks:
        lines += [f"| metric | rule | margin | baseline | candidate | change | {1 - 2 * r.alpha:.0%} CI "
                  "| p | power | result |",
                  "|---|---|---:|---:|---:|---:|---|---:|---:|---|"]
        for c in r.checks:
            ci = f"[{c.ci.low:+.4f}, {c.ci.high:+.4f}]" if c.ci else "n/a"
            lines.append(f"| {c.metric} | {c.rule} | {c.margin:g} | {c.mean_baseline:.4f} | {c.mean_candidate:.4f} "
                         f"| {c.delta:+.4f} | {ci} | {_fmt(_shown_p(c), '.4g')} "
                         f"| {_fmt(_power_cell(c), '.3f')} | {'pass' if c.passed else '**FAIL**'} |")
        lines += ["", POWER_NOTE, ""]
    problems = [f"{c.metric}: {reason}" for c in r.checks for reason in c.reasons] + r.failures
    lines += [f"- **fail**: {p}" for p in problems]
    lines += [f"- warning: {w}" for w in r.warnings]
    return "\n".join(lines).rstrip() + "\n"
