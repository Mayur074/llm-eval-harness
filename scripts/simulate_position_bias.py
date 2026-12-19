"""Check that PairwiseJudge's bias statistics recover a position bias we plant.

A simulated judge knows which of two answers is better. With probability
`bias` it ignores the answers and picks whichever was shown first; otherwise
it picks the better one. With order="both" each pair is judged twice, once
with the better answer first and once with it second, so in closed form:

    consistency          = 1 - bias        (only the better-second call can flip)
    first_position_rate  = (1 + bias) / 2  (better-first calls always pick first)
    win rate of better   = 1 - bias / 2    (an inconsistent pair counts as a tie)

The script runs the real judge code (prompting, parsing, order swapping,
summarize) against that simulated model and prints estimates next to the
expected values. It measures the harness, not any real model.

    python scripts/simulate_position_bias.py --n 500 --seeds 0 1 2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re

from llmeval.judges import PairwiseItem, PairwiseJudge, summarize
from llmeval.models import Completion, GenerationParams, ModelClient


class BiasedJudge(ModelClient):
    """Prefers the answer tagged GOOD, except that with probability `bias` it picks position A."""

    def __init__(self, bias: float, seed: int) -> None:
        self.bias = bias
        self.seed = seed
        self.name = f"sim-biased-{bias}"

    def _uniform(self, prompt: str) -> float:
        # Per-prompt randomness, so results don't depend on thread scheduling.
        digest = hashlib.sha256(f"{self.seed}:{prompt}".encode()).digest()
        return int.from_bytes(digest[:8], "big") / 2**64

    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion:
        first = re.search(r"<response_a>\n(.*?)\n</response_a>", prompt, re.DOTALL).group(1)  # type: ignore[union-attr]
        lazy = self._uniform(prompt) < self.bias  # ignore the content and pick whatever came first
        winner = "A" if lazy or first.startswith("GOOD") else "B"
        return Completion(text=json.dumps({"reasoning": "simulated", "winner": winner}))


def run(n: int, bias: float, seed: int) -> dict[str, float]:
    items = []
    for i in range(n):
        good, bad = f"GOOD answer {i}", f"BAD answer {i}"
        # half the pairs have the better answer as `a`, half as `b`
        a, b = (good, bad) if i % 2 == 0 else (bad, good)
        items.append(PairwiseItem(sample_id=str(i), input=f"question {i}", a=a, b=b))
    judge = PairwiseJudge(BiasedJudge(bias, seed), "helpfulness", order="both", concurrency=8)
    results = judge.compare_batch(items)
    s = summarize(results)
    better_wins = sum(r.winner == ("a" if i % 2 == 0 else "b") for i, r in enumerate(results))
    ties = sum(r.winner == "tie" for r in results)
    return {
        "consistency": s.consistency or 0.0,
        "first_position_rate": s.first_position_rate or 0.0,
        "better_win_rate": (better_wins + 0.5 * ties) / n,
        "errors": s.n_errors,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--biases", type=float, nargs="+", default=[0.0, 0.1, 0.3, 0.5])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    print(f"n={args.n} pairs per run, {2 * args.n} judge calls, order=both")
    print(f"{'bias':>5} {'seed':>4} | {'consistency':>11} {'exp':>5} | {'first_pos':>9} {'exp':>5} | "
          f"{'better_win':>10} {'exp':>5} | errors")
    for bias in args.biases:
        for seed in args.seeds:
            r = run(args.n, bias, seed)
            print(f"{bias:5.2f} {seed:4d} | {r['consistency']:11.3f} {1 - bias:5.3f} | "
                  f"{r['first_position_rate']:9.3f} {(1 + bias) / 2:5.3f} | "
                  f"{r['better_win_rate']:10.3f} {1 - bias / 2:5.3f} | {r['errors']}")


if __name__ == "__main__":
    main()
