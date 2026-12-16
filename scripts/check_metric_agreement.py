"""Check our BLEU and ROUGE against sacrebleu and rouge-score, and time both.

    pip install -e ".[dev]"
    python scripts/check_metric_agreement.py --n 2000 --seed 0

Pairs are random token sequences drawn from a small vocabulary with punctuation,
numbers and hyphens (synthetic, built to exercise the tokenizers, not to look
like real model output). Prints the max absolute difference per metric and
the time per pair for each implementation.
"""

from __future__ import annotations

import argparse
import platform
import random
import sys
import time
from collections.abc import Callable

import sacrebleu
from rouge_score import rouge_scorer

from llmeval.metrics import rouge_l, rouge_n, sentence_bleu

VOCAB = ["the", "cat", "sat", "on", "a", "mat", "dog", "ran", "to", "park", "Paris", "is", "capital", "of",
         "France", ",", ".", "3.5", "km", "e-mail", "U.S.", "(", ")", "it's", "100", "-", "?"]


def make_pairs(n: int, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    return [(" ".join(rng.choices(VOCAB, k=rng.randint(0, 30))), " ".join(rng.choices(VOCAB, k=rng.randint(1, 30))))
            for _ in range(n)]


def timed(fn: Callable[[str, str], float], pairs: list[tuple[str, str]]) -> tuple[list[float], float]:
    start = time.perf_counter()
    out = [fn(h, r) for h, r in pairs]
    return out, (time.perf_counter() - start) / len(pairs) * 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    pairs = make_pairs(args.n, args.seed)
    # one scorer per rouge type, so the reference timing is not charged for computing all three
    r1, r2, rl = (rouge_scorer.RougeScorer([t], use_stemmer=False) for t in ("rouge1", "rouge2", "rougeL"))

    checks = {
        "bleu": (lambda h, r: sentence_bleu(h, [r]), lambda h, r: sacrebleu.sentence_bleu(h, [r]).score / 100),
        "rouge_1": (lambda h, r: rouge_n(h, r, 1), lambda h, r: r1.score(r, h)["rouge1"].fmeasure),
        "rouge_2": (lambda h, r: rouge_n(h, r, 2), lambda h, r: r2.score(r, h)["rouge2"].fmeasure),
        "rouge_l": (rouge_l, lambda h, r: rl.score(r, h)["rougeL"].fmeasure),
    }
    print(f"python {sys.version.split()[0]}, {platform.processor() or platform.machine()}, "
          f"n={args.n} pairs, seed={args.seed}")
    print(f"{'metric':<8} {'max |diff|':>11} {'ours us/pair':>13} {'ref us/pair':>12}")
    for name, (ours, ref) in checks.items():
        a, t_ours = timed(ours, pairs)
        b, t_ref = timed(ref, pairs)
        diff = max(abs(x - y) for x, y in zip(a, b, strict=True))
        print(f"{name:<8} {diff:>11.2e} {t_ours:>13.1f} {t_ref:>12.1f}")


if __name__ == "__main__":
    main()
