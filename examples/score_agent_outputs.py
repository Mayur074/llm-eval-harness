"""Score two systems whose outputs were made outside llmeval, then compare them properly.

This is the pattern the multi-agent and fine-tuning projects use: the system
under test writes its answers somewhere (an agent loop, a Colab GPU run),
and llmeval only scores and compares them. Runs offline in under a second:

    python examples/score_agent_outputs.py

The "agents" here are two deterministic stand-ins built on the simulated
arithmetic model, so the numbers are synthetic and only show the workflow.
"""

from __future__ import annotations

import zlib
from pathlib import Path

from llmeval import Prediction, load_dataset, score_outputs
from llmeval.gate import GatePolicy, MetricGate, gate_scores
from llmeval.models import ArithmeticClient
from llmeval.stats import paired_bootstrap_ci, paired_permutation_test, wilson_ci

DATA = Path(__file__).parent.parent / "data" / "samples" / "arithmetic_200.jsonl"


def fake_agent(error_rate: float, seed: int):
    """Stand-in for an agent: answers, reports its own token use, sometimes fails outright."""
    model = ArithmeticClient(error_rate=error_rate, seed=seed)

    def answer(sample_id: str, question: str) -> Prediction:
        if zlib.crc32(f"{seed}:{sample_id}".encode()) % 50 == 0:  # a few runs blow their tool budget
            return Prediction(sample_id=sample_id, output="", error="BudgetExceeded: 8 tool calls")
        done = model.complete(f"Q: {question}\nA:")
        return Prediction(sample_id=sample_id, output=done.text,
                          input_tokens=done.input_tokens, output_tokens=done.output_tokens)

    return answer


def main() -> None:
    samples = load_dataset(DATA)
    baseline_agent, new_agent = fake_agent(0.12, seed=0), fake_agent(0.08, seed=1)
    runs = {}
    for name, agent in [("single-agent", baseline_agent), ("agent+critic", new_agent)]:
        outputs = [agent(s.id, s.input) for s in samples]
        runs[name] = score_outputs(samples, outputs, ["exact_match"], model_name=f"external:{name}",
                                   dataset_name="arithmetic_200")

    a, b = runs["single-agent"], runs["agent+critic"]
    for name, run in runs.items():
        hits = round(run.aggregates["exact_match"] * len(run.samples))
        ci = wilson_ci(hits, len(run.samples))
        print(f"{name:<13} exact_match {ci.estimate:.3f} [{ci.low:.3f}, {ci.high:.3f}]  "
              f"errors {run.n_errors}  tokens in {run.stats.input_tokens}")

    # Pair the two runs sample by sample: same questions, so the difference is far less noisy
    # than comparing two independent accuracies.
    sa = [s.scores["exact_match"] for s in a.samples]
    sb = [s.scores["exact_match"] for s in b.samples]
    diff = paired_bootstrap_ci(sa, sb)
    test = paired_permutation_test(sa, sb)
    print(f"difference (critic - single) {diff.estimate:+.3f} [{diff.low:+.3f}, {diff.high:+.3f}], "
          f"p = {test.p_value:.3f} (paired sign-flip test, n = {test.n})")

    # The same check a CI gate would make: fail if the new system is significantly worse.
    policy = GatePolicy(metrics={"exact_match": MetricGate(margin=0.0)})
    (check,) = gate_scores({"exact_match": sa}, {"exact_match": sb}, policy)
    print(f"gate: {'pass' if check.passed else 'FAIL'}, one-sided p = {check.p_value:.3f}"
          + (f" ({'; '.join(check.reasons)})" if check.reasons else ""))


if __name__ == "__main__":
    main()
