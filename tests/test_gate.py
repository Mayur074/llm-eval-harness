from pathlib import Path

import pytest
import yaml

from llmeval.cli import EXIT_GATE_FAILED, EXIT_OK, EXIT_USAGE, main
from llmeval.config import load_config, parse_config
from llmeval.experiment import run_from_config
from llmeval.gate import (
    GatePolicy,
    GatePolicyError,
    format_gate,
    format_gate_markdown,
    gate_runs,
    gate_scores,
    load_policy,
)
from llmeval.models import ArithmeticClient, ConfigError, make_client
from llmeval.models.simulated import UNPARSEABLE_ANSWER
from llmeval.store import save_run

ROOT = Path(__file__).parent.parent
DATA = ROOT / "data" / "samples" / "arithmetic_200.jsonl"
SIM_CONFIG = ROOT / "configs" / "arithmetic_sim.yaml"
POLICY_FILE = ROOT / "gates" / "arithmetic.yaml"


def record(error_rate=0.10, seed=0, *, limit=None, metrics=("exact_match",), path=DATA):
    raw = {"name": "g", "model": {"spec": "sim:arithmetic"}, "dataset": {"path": str(path), "limit": limit},
           "metrics": list(metrics), "template": "Q: {input}\nA:"}
    rec = run_from_config(parse_config(raw, ROOT), client=ArithmeticClient(error_rate, seed))
    rec.manifest.git.commit, rec.manifest.git.dirty = "a" * 40, False
    return rec


def policy(**changes):
    raw = {"metrics": {"exact_match": {}}, **changes}
    return GatePolicy.model_validate(raw)


def check(result, metric="exact_match"):
    return next(c for c in result.checks if c.metric == metric)


# --- the simulated model ---------------------------------------------------------------------------

def test_arithmetic_client_is_right_without_errors():
    client = ArithmeticClient(0.0)
    assert client.answer("Q: What is 59 + 63?\nA:") == "122"
    assert client.answer("What is 43 - 75?") == "-32"
    assert client.answer("What is 7 * 6?") == "42"
    assert client.answer("What is the capital of France?") == UNPARSEABLE_ANSWER


def test_arithmetic_errors_only_grow_with_error_rate():
    prompts = [f"What is {a} + 17?" for a in range(500)]
    wrong = {r: {p for p in prompts if ArithmeticClient(r).answer(p) != ArithmeticClient(0).answer(p)}
             for r in (0.1, 0.15, 0.3)}
    assert wrong[0.1] <= wrong[0.15] <= wrong[0.3]
    assert 0.05 < len(wrong[0.1]) / 500 < 0.15 and 0.24 < len(wrong[0.3]) / 500 < 0.36


def test_arithmetic_seed_moves_the_errors():
    prompts = [f"What is {a} - 3?" for a in range(300)]
    a = {p for p in prompts if ArithmeticClient(0.2, seed=0).answer(p) != str(int(p.split()[2]) - 3)}
    b = {p for p in prompts if ArithmeticClient(0.2, seed=1).answer(p) != str(int(p.split()[2]) - 3)}
    assert a != b and a & b  # different errors, some overlap


@pytest.mark.parametrize("rate", [-0.1, 1.5])
def test_arithmetic_rejects_bad_error_rate(rate):
    with pytest.raises(ConfigError):
        ArithmeticClient(rate)


def test_factory_builds_simulated_models():
    assert make_client("sim:arithmetic", error_rate=0.0).name == "sim:arithmetic"
    with pytest.raises(ConfigError, match="unknown simulated model"):
        make_client("sim:chess")
    with pytest.raises(ConfigError, match="missing a model name"):
        make_client("sim")


# --- policy -------------------------------------------------------------------------------------

def test_policy_defaults_and_null_entries():
    p = GatePolicy.model_validate(yaml.safe_load("metrics:\n  exact_match:\n  f1: {rule: non_inferior, margin: 0.1}"))
    assert p.rule_for("exact_match") == "no_significant_drop" and p.metrics["exact_match"].margin == 0.0
    assert p.rule_for("f1") == "non_inferior"


def test_policy_rejects_non_inferior_without_margin():
    with pytest.raises(ValueError, match="positive margin"):
        policy(metrics={"exact_match": {"rule": "non_inferior"}})
    with pytest.raises(ValueError, match="positive margin"):
        policy(rule="non_inferior")  # inherited from the default


@pytest.mark.parametrize("raw", [
    {"metrics": {}},
    {"metrics": {"exact_match": {"margin": -0.1}}},
    {"metrics": {"exact_match": {"tolerance": 0.1}}},  # typo for margin
    {"metrics": {"exact_match": {}}, "alpha": 0.5},
    {"metrics": {"exact_match": {}}, "rule": "vibes"},
])
def test_policy_validation(raw):
    with pytest.raises(ValueError):
        GatePolicy.model_validate(raw)


def test_load_policy_errors(tmp_path):
    with pytest.raises(GatePolicyError, match="cannot read"):
        load_policy(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("metrics: [unclosed")
    with pytest.raises(GatePolicyError, match="not valid YAML"):
        load_policy(bad)
    bad.write_text("- a list")
    with pytest.raises(GatePolicyError, match="mapping"):
        load_policy(bad)
    bad.write_text("metrics: {exact_match: {rule: non_inferior}}")
    with pytest.raises(GatePolicyError, match="positive margin"):
        load_policy(bad)


def test_shipped_policy_loads():
    p = load_policy(POLICY_FILE)
    assert set(p.metrics) == {"exact_match", "char_similarity"}
    assert set(p.metrics) <= {m.result_name for m in load_config(SIM_CONFIG).metrics}


# --- decisions ----------------------------------------------------------------------------------

def test_identical_runs_pass_and_report_no_power():
    base = record()
    r = gate_runs(base, base, policy())
    assert r.passed and r.failures == []
    c = check(r)
    assert c.delta == 0 and c.p_value == 1.0 and c.detectable_drop is None
    assert any("compares a run with itself" in w for w in r.warnings)


def test_regression_fails_with_the_exact_one_sided_p():
    base, cand = record(0.10), record(0.15)
    r = gate_runs(base, cand, policy())
    c = check(r)
    n_new_errors = round(-c.delta * c.n)
    assert n_new_errors == 7 and not r.passed and not c.passed
    # Errors only grow with error_rate, so all 7 changes are losses: exact p = 2**-7.
    assert c.p_value == pytest.approx(2.0**-7)
    assert "significant drop" in c.reasons[0]


def test_one_sided_p_matches_exact_mcnemar():
    scipy_stats = pytest.importorskip("scipy.stats")
    base, cand = record(0.10, seed=0, limit=70), record(0.12, seed=1, limit=70)  # churn: wins and losses
    c = check(gate_runs(base, cand, policy(n_permutations=100)))
    sb = {s.sample_id: s.scores["exact_match"] for s in base.result.samples}
    sc = {s.sample_id: s.scores["exact_match"] for s in cand.result.samples}
    losses = sum(sb[k] > sc[k] for k in sb)
    wins = sum(sb[k] < sc[k] for k in sb)
    assert wins and losses and wins + losses <= 16  # exact enumeration, so no Monte Carlo noise
    expected = scipy_stats.binomtest(losses, wins + losses, 0.5, alternative="greater").pvalue
    assert c.p_value == pytest.approx(expected, abs=1e-12)


def test_improvement_passes():
    r = gate_runs(record(0.15), record(0.10), policy())
    assert r.passed and check(r).delta > 0 and check(r).p_value == 1.0


def test_margin_absorbs_a_small_drop():
    base, cand = record(0.10), record(0.15)  # 3.5-point drop
    assert gate_runs(base, cand, policy(metrics={"exact_match": {"margin": 0.05}})).passed
    assert not gate_runs(base, cand, policy(metrics={"exact_match": {"margin": 0.01}})).passed


def test_floor_fails_even_without_a_drop():
    base = record(0.30)
    r = gate_runs(base, base, policy(metrics={"exact_match": {"min_value": 0.8}}))
    assert not r.passed and "below the floor" in check(r).reasons[0]


def test_small_drop_on_small_suite_passes_with_a_power_warning():
    # 2 new errors in 40 samples: a 5-point drop, but p = 0.25 for 2 of 2 discordant pairs.
    r = gate_runs(record(0.10, limit=40), record(0.20, limit=40), policy())
    c = check(r)
    assert r.passed and c.delta == pytest.approx(-0.05) and c.p_value == pytest.approx(0.25)
    assert c.detectable_drop > 0.05
    assert any("can only reliably detect drops of" in w for w in r.warnings)


def test_holm_adjusts_across_drop_tested_metrics_only():
    base, cand = record(0.10, metrics=("exact_match", "f1")), record(0.15, metrics=("exact_match", "f1"))
    r = gate_runs(base, cand, policy(metrics={"exact_match": {}, "f1": {}}))
    em, f1 = check(r), check(r, "f1")
    assert em.p_value_holm == pytest.approx(min(1.0, 2 * min(em.p_value, f1.p_value)))
    assert em.p_value_holm >= em.p_value
    mixed = gate_runs(base, cand, policy(metrics={"exact_match": {}, "f1": {"rule": "non_inferior", "margin": 0.1}}))
    assert check(mixed).p_value_holm == check(mixed).p_value and check(mixed, "f1").p_value_holm is None


def test_non_inferior_needs_evidence():
    base = record(0.10)
    pol = policy(metrics={"exact_match": {"rule": "non_inferior", "margin": 0.02}})
    unchanged = gate_runs(base, base, pol)
    # All 200 shifted differences equal +0.02: every sign flip but the observed one is less extreme.
    assert unchanged.passed and check(unchanged).p_value < 0.001
    worse = gate_runs(base, record(0.15), pol)
    c = check(worse)
    assert not worse.passed and c.p_value >= 0.05 and "cannot rule out a drop of 0.02" in c.reasons[0]
    assert c.p_value_holm is None  # intersection-union: no multiplicity adjustment
    assert c.ci is not None and c.ci.confidence == pytest.approx(0.90)  # reported, not used for the decision


def test_non_inferior_p_is_the_mirror_of_the_drop_test():
    sb = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    sc = [1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    pol = policy(metrics={"drop": {"margin": 0.1}, "ni": {"rule": "non_inferior", "margin": 0.1}})
    drop, ni = gate_scores({"drop": sb, "ni": sb}, {"drop": sc, "ni": sc}, pol)
    # Same shifted differences, opposite tails: the two exact p-values overlap only in ties.
    assert drop.p_value + ni.p_value >= 1.0
    assert drop.passed and not ni.passed


def test_non_inferior_warns_when_the_margin_is_too_tight_for_the_data():
    r = gate_runs(record(0.10, seed=0), record(0.10, seed=1),
                  policy(metrics={"exact_match": {"rule": "non_inferior", "margin": 0.01}}))
    assert check(r).passable_margin > 0.01
    assert any("less than 80% of the time" in w for w in r.warnings)


def test_gate_scores_works_on_plain_arrays():
    pol = policy(metrics={"acc": {}, "score": {"rule": "non_inferior", "margin": 0.5}})
    base = {"acc": [1.0] * 20, "score": [3.0, 4.0] * 10}
    cand = {"acc": [0.0] * 8 + [1.0] * 12, "score": [3.0, 4.0] * 10}
    acc, score = gate_scores(base, cand, pol)
    assert not acc.passed and acc.p_value == pytest.approx(2.0**-8)
    assert score.passed and score.candidate_aggregate == pytest.approx(3.5) and score.p_value_holm is None
    with pytest.raises(ValueError, match="must be in both"):
        gate_scores({"acc": [1.0, 1.0]}, {}, pol)
    with pytest.raises(ValueError, match="same number"):
        gate_scores({"acc": [1.0, 1.0]}, {"acc": [1.0]}, pol)


def test_top_level_api_exports_the_gate():
    import llmeval
    assert llmeval.gate_runs is gate_runs and llmeval.load_policy is load_policy


# --- run-level failures -------------------------------------------------------------------------

def test_missing_candidate_samples_fail_unless_allowed():
    base, cand = record(), record(limit=150)
    r = gate_runs(base, cand, policy())
    assert not r.passed and any("50 baseline sample(s) missing" in f for f in r.failures)
    relaxed = gate_runs(base, cand, policy(require_all_samples=False))
    assert relaxed.passed and relaxed.n_paired == 150
    assert any("missing" in w for w in relaxed.warnings)


def test_extra_candidate_samples_are_ignored_with_a_warning():
    r = gate_runs(record(limit=150), record(), policy())
    assert r.passed and r.n_paired == 150 and any("not in the baseline" in w for w in r.warnings)


def test_different_dataset_file_fails(tmp_path):
    copy = tmp_path / "arith.jsonl"
    copy.write_text(DATA.read_text() + '{"id": "extra", "question": "What is 1 + 1?", "answer": "2"}\n')
    r = gate_runs(record(), record(path=copy), policy(require_all_samples=False))
    assert not r.passed and any("sha256" in f for f in r.failures)
    assert gate_runs(record(), record(path=copy), policy(require_same_dataset=False)).passed


def test_new_errors_fail():
    base, cand = record(), record()
    cand.result.samples[0].error = "timeout"
    cand.result.n_errors = 1
    r = gate_runs(base, cand, policy())
    assert not r.passed and any("failed sample" in f for f in r.failures)
    assert gate_runs(base, cand, policy(max_new_errors=1)).passed


def test_gated_metric_missing_from_a_run_fails():
    r = gate_runs(record(), record(), policy(metrics={"exact_match": {}, "rouge_l": {}}))
    assert not r.passed
    assert any("'rouge_l' is missing from the baseline and candidate" in f for f in r.failures)
    assert [c.metric for c in r.checks] == ["exact_match"]


def test_too_few_shared_samples_fail_without_statistics():
    r = gate_runs(record(limit=1), record(limit=1), policy())
    assert not r.passed and r.checks == [] and any("at least 2" in f for f in r.failures)


# --- output and CLI -----------------------------------------------------------------------------

def test_text_and_markdown_output():
    r = gate_runs(record(0.10), record(0.15), policy())
    text = format_gate(r)
    assert text.startswith("gate FAILED") and "FAIL exact_match: significant drop" in text
    md = format_gate_markdown(r)
    assert md.startswith("### Eval gate: FAILED") and "| exact_match | no_significant_drop |" in md
    assert "**FAIL**" in md and md.endswith("\n")


def _saved(rec, root):
    return save_run(rec, root, index=False)


def test_cli_gate_exit_codes_and_summary(tmp_path, capsys):
    base = _saved(record(0.10, metrics=("exact_match",)), tmp_path / "a")
    same = _saved(record(0.10, metrics=("exact_match",)), tmp_path / "b")
    worse = _saved(record(0.20, metrics=("exact_match",)), tmp_path / "c")
    pol = tmp_path / "policy.yaml"
    pol.write_text("metrics:\n  exact_match: {min_value: 0.5}\n")
    summary = tmp_path / "summary.md"
    summary.write_text("# earlier step\n")

    assert main(["gate", str(base), str(same), "--policy", str(pol), "--summary-file", str(summary)]) == EXIT_OK
    assert "gate PASSED" in capsys.readouterr().out
    assert main(["gate", str(base), str(worse), "--policy", str(pol), "--summary-file", str(summary)]) \
        == EXIT_GATE_FAILED
    text = summary.read_text()
    assert text.startswith("# earlier step\n")  # appended, not overwritten
    assert "Eval gate: passed" in text and "Eval gate: FAILED" in text

    assert main(["gate", str(base), str(worse), "--policy", str(pol), "--json"]) == EXIT_GATE_FAILED
    assert '"passed": false' in capsys.readouterr().out


def test_cli_gate_bad_policy_is_a_usage_error(tmp_path, capsys):
    base = _saved(record(), tmp_path / "a")
    pol = tmp_path / "policy.yaml"
    pol.write_text("metrics: {exact_match: {rule: non_inferior}}\n")
    assert main(["gate", str(base), str(base), "--policy", str(pol)]) == EXIT_USAGE
    assert "positive margin" in capsys.readouterr().err


def test_shipped_suite_and_policy_catch_a_simulated_regression(tmp_path):
    def run(*overrides):
        rec = run_from_config(load_config(SIM_CONFIG, list(overrides)))
        return save_run(rec, tmp_path / str(len(list(tmp_path.iterdir()))), index=False)

    base, same, worse = run(), run(), run("model.kwargs.error_rate=0.15")
    assert main(["gate", str(base), str(same), "--policy", str(POLICY_FILE)]) == EXIT_OK
    assert main(["gate", str(base), str(worse), "--policy", str(POLICY_FILE)]) == EXIT_GATE_FAILED


def test_committed_baseline_passes_its_own_gate(tmp_path):
    # Fails when scoring changes without a baseline refresh; see the README for the refresh command.
    cand = save_run(run_from_config(load_config(SIM_CONFIG)), tmp_path, index=False)
    assert main(["gate", str(ROOT / "baselines" / "arithmetic_sim"), str(cand), "--policy", str(POLICY_FILE)]) \
        == EXIT_OK
