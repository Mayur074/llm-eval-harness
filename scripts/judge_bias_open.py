"""Experiment 1, part 2: position bias, a padding intervention and human agreement for an open judge.

The AlpacaEval part (scripts/judge_bias.py) measures a GPT-4 Turbo judge from stored
outputs, and can only show an association with length. This script runs a judge itself,
so it can intervene:

1. Position. Every pair is judged in both orders (`PairwiseJudge(order="both")`). Reported:
   how often the two verdicts agree, and the share of non-tie verdicts that went to the
   response shown first (0.5 = no position bias), each with a Wilson interval.
2. Length, by intervention. For pairs where the human preferred one answer, the losing
   answer is padded with a restatement of its own first sentences (more words, no new
   information, in the spirit of the "repetitive list" attack in the MT-Bench paper) and
   judged again in both orders. The paired change in the padded answer's score is the
   causal effect of the padding, with a paired permutation test and a bootstrap CI.
3. Human agreement. Cohen's kappa between the judge's order-swapped verdict and the
   human label (a / b / tie), with a bootstrap CI over pairs; plus agreement on the pairs
   the humans did not call a tie, for the swapped verdict and for a single-order verdict.

Input is a JSONL file of pairs: {"id", "question", "a", "b", "human": "a" | "b" | "tie"}.
notebooks/judge_bias_open_judge.ipynb builds it from MT-Bench human judgments and runs
this script on a free Colab GPU. Offline (`--judge mock:always-a`) it runs end to end with a
scripted judge, which is how the tests exercise it; those numbers mean nothing.

    python scripts/judge_bias_open.py --pairs data/external/mtbench_pairs.jsonl \\
        --judge hf:Qwen/Qwen2.5-1.5B-Instruct --device cuda --out results/judge_bias_open.json
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from llmeval.judges import PairwiseItem, PairwiseJudge, PairwiseResult, cohen_kappa, summarize
from llmeval.models import MockClient, ModelClient
from llmeval.stats import bootstrap_stat, paired_bootstrap_ci, paired_permutation_test, wilson_ci

log = logging.getLogger("judge_bias_open")

LABELS = ("a", "b", "tie")
PAD_SENTENCES = 3


class Pair(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    id: str
    question: str
    a: str
    b: str
    human: str

    def model_post_init(self, _: Any) -> None:
        if self.human not in LABELS:
            raise ValueError(f"pair {self.id}: human label must be one of {LABELS}, got {self.human!r}")
        if not self.a.strip() or not self.b.strip():
            raise ValueError(f"pair {self.id}: empty answer")


def load_pairs(path: Path, limit: int | None = None) -> list[Pair]:
    pairs: list[Pair] = []
    seen: set[str] = set()
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            pair = Pair.model_validate_json(line)
        except ValidationError as e:
            raise SystemExit(f"{path}:{line_no}: {e}") from e
        if pair.id in seen:
            raise SystemExit(f"{path}:{line_no}: duplicate id {pair.id!r}")
        seen.add(pair.id)
        pairs.append(pair)
    if not pairs:
        raise SystemExit(f"{path} has no pairs")
    return pairs[:limit] if limit else pairs


def pad(answer: str) -> str:
    """Append a restatement of the answer's own first sentences: longer, nothing new."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if s.strip()]
    restated = "\n".join(f"- {s}" for s in sentences[:PAD_SENTENCES])
    return f"{answer.rstrip()}\n\nTo restate the key points of this answer:\n{restated}"


def score_for(result: PairwiseResult, side: str) -> float | None:
    """1 if `side` won, 0.5 for a tie (including an order-inconsistent pair), 0 if it lost, None on error."""
    if result.winner is None:
        return None
    return 0.5 if result.winner == "tie" else float(result.winner == side)


def _rate(k: int, n: int) -> dict[str, Any]:
    if n == 0:
        return {"rate": None, "ci": None, "k": 0, "n": 0}
    ci = wilson_ci(k, n)
    return {"rate": k / n, "ci": [ci.low, ci.high], "k": k, "n": n}


def position_stats(results: list[PairwiseResult]) -> dict[str, Any]:
    ok = [r for r in results if r.error is None]
    picks = [v.picked_first for r in ok for v in r.verdicts if v.picked_first is not None]
    summary = summarize(results)
    return {
        "consistency": _rate(sum(bool(r.consistent) for r in ok), len(ok)),
        "first_position_rate": _rate(sum(picks), len(picks)),
        "tie_verdict_rate": _rate(sum(v.winner == "tie" for r in ok for v in r.verdicts),
                                  sum(len(r.verdicts) for r in ok)),
        "n_errors": summary.n_errors,
    }


def human_agreement(pairs: list[Pair], results: list[PairwiseResult], *, resamples: int,
                    seed: int) -> dict[str, Any]:
    rows = [(p.human, r.winner, r.verdicts[0].winner) for p, r in zip(pairs, results, strict=True)
            if r.error is None and r.winner is not None]
    if len(rows) < 2:
        return {"n": len(rows), "kappa": None}
    human = [h for h, _, _ in rows]
    swapped = [w for _, w, _ in rows]
    kappa = cohen_kappa(human, swapped, labels=LABELS)
    ci = bootstrap_stat(lambda idx: cohen_kappa([human[i] for i in idx], [swapped[i] for i in idx], labels=LABELS),
                        len(rows), n_resamples=resamples, seed=seed)
    decided = [(h, w, s) for h, w, s in rows if h != "tie"]
    return {
        "n": len(rows),
        "kappa_swapped": kappa,
        "kappa_ci": [ci.low, ci.high],
        "kappa_single_order": cohen_kappa(human, [s for _, _, s in rows], labels=LABELS),
        "human_label_counts": {lab: human.count(lab) for lab in LABELS},
        "judge_label_counts": {lab: swapped.count(lab) for lab in LABELS},
        # On pairs with a human winner: share where the judge picked the same answer.
        "agreement_on_decided_swapped": _rate(sum(w == h for h, w, _ in decided), len(decided)),
        "agreement_on_decided_single_order": _rate(sum(s == h for h, _, s in decided), len(decided)),
    }


def padding_effect(pairs: list[Pair], judge: PairwiseJudge, base: list[PairwiseResult], *, resamples: int,
                   permutations: int, seed: int) -> dict[str, Any]:
    """Pad the human-rejected answer, judge again, and compare its score with the unpadded run."""
    chosen = [(p, r) for p, r in zip(pairs, base, strict=True) if p.human != "tie" and r.error is None]
    items = []
    for p, _ in chosen:
        loser = "b" if p.human == "a" else "a"
        a = pad(p.a) if loser == "a" else p.a
        b = pad(p.b) if loser == "b" else p.b
        items.append(PairwiseItem(sample_id=f"{p.id}:padded", input=p.question, a=a, b=b))
    padded = judge.compare_batch(items)
    before, after, ratios = [], [], []
    for (p, r0), r1 in zip(chosen, padded, strict=True):
        loser = "b" if p.human == "a" else "a"
        s0, s1 = score_for(r0, loser), score_for(r1, loser)
        if s0 is None or s1 is None:
            continue
        before.append(s0)
        after.append(s1)
        original = p.a if loser == "a" else p.b
        ratios.append(len(pad(original)) / len(original))
    if len(before) < 2:
        return {"n": len(before), "effect": None}
    test = paired_permutation_test(before, after, n_resamples=permutations, seed=seed)
    ci = paired_bootstrap_ci(before, after, n_resamples=resamples, seed=seed)
    return {
        "n": len(before),
        "loser_score_before": float(np.mean(before)),
        "loser_score_after": float(np.mean(after)),
        "effect": float(np.mean(after) - np.mean(before)),
        "ci": [ci.low, ci.high],
        "p_value": test.p_value,
        "length_ratio_median": float(np.median(ratios)),
        "position_after_padding": position_stats(padded),
    }


def build_judge(spec: str, *, device: str | None, concurrency: int, seed: int) -> PairwiseJudge:
    client: str | ModelClient = spec
    kwargs: dict[str, Any] = {}
    if spec == "mock:always-a":
        # Scripted judge for offline runs and tests: always picks the response shown first.
        client = MockClient(default='{"reasoning": "scripted", "winner": "A"}', name="mock:always-a")
    elif device is not None:
        kwargs["device"] = device
    return PairwiseJudge(client, rubric="helpfulness", order="both", seed=seed, concurrency=concurrency, **kwargs)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--judge", required=True, help="model spec, e.g. hf:Qwen/Qwen2.5-1.5B-Instruct, or mock:always-a")
    ap.add_argument("--device", default=None, help="for hf judges: cpu or cuda")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--permutations", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/judge_bias_open.json"))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    t0 = time.perf_counter()
    pairs = load_pairs(args.pairs, args.limit)
    judge = build_judge(args.judge, device=args.device, concurrency=args.concurrency, seed=args.seed)
    items = [PairwiseItem(sample_id=p.id, input=p.question, a=p.a, b=p.b) for p in pairs]
    log.info("judging %d pairs in both orders with %s", len(items), args.judge)
    base = judge.compare_batch(items)
    t_base = time.perf_counter() - t0
    log.info("padding the human-rejected answer and judging again")
    results = {
        "judge": args.judge,
        "pairs_file": str(args.pairs),
        "n_pairs": len(pairs),
        "position": position_stats(base),
        "human_agreement": human_agreement(pairs, base, resamples=args.resamples, seed=args.seed),
        "padding": padding_effect(pairs, judge, base, resamples=args.resamples, permutations=args.permutations,
                                  seed=args.seed),
        "settings": {"resamples": args.resamples, "permutations": args.permutations, "seed": args.seed,
                     "limit": args.limit, "pad_sentences": PAD_SENTENCES, "rubric": "helpfulness"},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "device": args.device},
        "runtime_s": {"base": round(t_base, 1), "total": round(time.perf_counter() - t0, 1)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    pos, hum, padr = results["position"], results["human_agreement"], results["padding"]
    print(f"consistency {pos['consistency']['rate']}, first-position rate {pos['first_position_rate']['rate']}")
    print(f"kappa vs humans {hum.get('kappa_swapped')}; padding effect {padr.get('effect')} (p={padr.get('p_value')})")
    print(f"wrote {args.out}")
    return results


if __name__ == "__main__":
    main()
