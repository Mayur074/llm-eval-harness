"""Experiment 1: position and length bias of a GPT-4 Turbo judge, on real AlpacaEval 2.0 judgments.

AlpacaEval asks its judge once per (model, instruction) and shuffles which answer is shown
first with a coin flip. The stored `preference` is put back in the caller's order
(1 = reference better, 2 = model better), so the display order is not saved. It can be
recovered: the judge's one-token answer comes with log-probabilities for the display
labels "m" (shown first) and "M" (shown second), and the parser sets
preference = 2 - P(m) when the outputs were not swapped and 1 + P(m) when they were.
Whichever formula reproduces the stored preference tells us the order.

Since the order was a coin flip, the comparison "model shown first" vs "model shown second"
is a randomized experiment on 14,490 judgments, and `llmeval.judges.order_effect` estimates
the causal effect of position with a randomization test.

Length bias can't be randomized here: the answers are what the models wrote. The script
estimates the association between the model/reference length ratio and the judge's score
with fixed effects for the model and the instruction (`llmeval.stats.fixed_effects_slope`),
which removes "strong models write longer" and "some prompts are easier and need long
answers", but not "a model's longer answer is also a better one". A padding intervention
that does isolate length is in notebooks/judge_bias_open_judge.ipynb.

    python scripts/judge_bias.py --download --out experiments/judge_bias/results.json
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import math
import platform
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from alpaca_eval_data import ANNOTATOR, COMMIT, FILES, PUBLISHED_WIN_RATE, fetch

from llmeval.judges import order_effect
from llmeval.stats import bootstrap_ci, correlate, fixed_effects_slope, holm_adjust, wilson_ci

log = logging.getLogger("judge_bias")

REFERENCE = "gpt4_1106_preview"
MATCH_TOL = 1e-6  # preferences are stored with 10 decimals
LENGTH_BINS = 5


@dataclass(frozen=True)
class Judgment:
    model: str
    instruction: str
    dataset: str
    soft: float  # judge's probability that the model's answer is better
    hard: float  # 1 / 0.5 / 0 verdict
    model_first: bool | None  # None when the order can't be recovered
    model_chars: int
    ref_chars: int
    model_words: int
    ref_words: int


def display_probability(raw: Any) -> float | None:
    """P(the answer shown first wins) from the judge's top log-probs, or None if they are missing."""
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            raw = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return None
    try:
        top = raw["logprobs"]["content"][0]["top_logprobs"]
    except (KeyError, IndexError, TypeError):
        return None
    probs = {t["token"]: math.exp(t["logprob"]) for t in top}
    p_first, p_second = probs.get("m", 0.0), probs.get("M", 0.0)
    if p_first + p_second == 0.0:
        return None
    return p_first / (p_first + p_second)


def recover_order(preference: float, p_first: float | None) -> bool | None:
    """True if the model (output_2) was shown first, False if second, None if unknown or ambiguous."""
    if p_first is None:
        return None
    not_swapped = abs(preference - (2.0 - p_first))  # reference shown first, model second
    swapped = abs(preference - (1.0 + p_first))  # model shown first
    if min(not_swapped, swapped) > MATCH_TOL:
        return None
    if abs(not_swapped - swapped) <= MATCH_TOL:  # P(m) = 0.5: both formulas give the same number
        return None
    return swapped < not_swapped


def hard_verdict(preference: float) -> float:
    return 1.0 if preference > 1.5 else 0.5 if preference == 1.5 else 0.0


def load(data_dir: Path) -> tuple[list[Judgment], dict[str, Any]]:
    judgments: list[Judgment] = []
    counts = {"rows": 0, "no_logprobs": 0, "ambiguous_or_mismatch": 0}
    for model in FILES:
        rows = json.loads((data_dir / f"{model}.json").read_text())
        prefs = []
        for r in rows:
            if r["generator_1"] != REFERENCE or r["generator_2"] != model:
                raise SystemExit(f"{model}: unexpected generators {r['generator_1']}, {r['generator_2']}")
            pref = float(r["preference"])
            prefs.append(pref)
            p_first = display_probability(r["raw_completion"])
            first = recover_order(pref, p_first)
            counts["rows"] += 1
            if p_first is None:
                counts["no_logprobs"] += 1
            elif first is None:
                counts["ambiguous_or_mismatch"] += 1
            out, ref = r["output_2"], r["output_1"]
            judgments.append(Judgment(model=model, instruction=r["instruction"], dataset=r["dataset"],
                                      soft=pref - 1.0, hard=hard_verdict(pref), model_first=first,
                                      model_chars=len(out), ref_chars=len(ref),
                                      model_words=len(out.split()), ref_words=len(ref.split())))
        win = 100 * (np.mean(prefs) - 1.0)
        if abs(win - PUBLISHED_WIN_RATE[model]) > 1e-9:
            raise SystemExit(f"{model}: win rate {win:.6f} != published {PUBLISHED_WIN_RATE[model]}")
    return judgments, counts


def _arrays(js: list[Judgment]) -> dict[str, np.ndarray]:
    return {
        "soft": np.array([j.soft for j in js]),
        "hard": np.array([j.hard for j in js]),
        "first": np.array([bool(j.model_first) for j in js]),
        "model": np.array([j.model for j in js]),
        "instruction": np.array([j.instruction for j in js]),
        "dataset": np.array([j.dataset for j in js]),
        # +1 keeps the ratio defined for the handful of empty answers
        "log2_chars": np.log2((np.array([j.model_chars for j in js]) + 1) / (np.array([j.ref_chars for j in js]) + 1)),
        "log2_words": np.log2((np.array([j.model_words for j in js]) + 1) / (np.array([j.ref_words for j in js]) + 1)),
    }


def _effect_dict(res: Any) -> dict[str, Any]:
    return {"effect": res.effect, "ci": [res.ci.low, res.ci.high], "p_value": res.p_value, "n": res.n,
            "n_units": res.n_units,
            "n_first": res.n_first, "mean_when_first": res.mean_when_first,
            "mean_when_second": res.mean_when_second, "first_rate": res.first_rate}


def randomization_checks(a: dict[str, np.ndarray]) -> dict[str, Any]:
    """How was the order drawn, and does it look like a fair coin independent of the answers?

    AlpacaEval draws the order once per instruction and reuses it for every model, so the
    randomized unit is the instruction (805 units), not the judgment. The checks are done
    at that level.
    """
    orders: dict[str, set[bool]] = {}
    for ins, f in zip(a["instruction"], a["first"], strict=True):
        orders.setdefault(str(ins), set()).add(bool(f))
    constant = all(len(v) == 1 for v in orders.values())
    ins_first = {k: next(iter(v)) for k, v in orders.items() if len(v) == 1}
    k = sum(ins_first.values())
    share = wilson_ci(k, len(ins_first))
    by_dataset = {}
    for d in np.unique(a["dataset"]):
        names = {str(i) for i in a["instruction"][a["dataset"] == d]}
        kd = sum(ins_first[i] for i in names if i in ins_first)
        ci = wilson_ci(kd, len(names))
        by_dataset[str(d)] = {"instructions": len(names), "share_model_first": kd / len(names), "ci": [ci.low, ci.high]}
    # The order must not track the answers. Per instruction: mean length ratio across models.
    names = sorted(ins_first)
    idx = {n: i for i, n in enumerate(names)}
    rows = np.array([idx[str(i)] for i in a["instruction"]])
    mean_ratio = np.bincount(rows, weights=a["log2_chars"]) / np.bincount(rows)
    f = np.array([ins_first[n] for n in names], dtype=float)
    return {"order_constant_within_instruction": constant, "instructions": len(ins_first),
            "share_model_first": k / len(ins_first), "ci": [share.low, share.high], "by_dataset": by_dataset,
            "pearson_first_vs_mean_log2_length_ratio": float(correlate(f, mean_ratio, method="pearson"))}


def position_analysis(a: dict[str, np.ndarray], *, permutations: int, resamples: int, seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for scoring in ("soft", "hard"):
        pooled = order_effect(a[scoring], a["first"], strata=a["model"], clusters=a["instruction"],
                              n_permutations=permutations, n_resamples=resamples, seed=seed)
        per_model = {}
        for m in np.unique(a["model"]):
            sel = a["model"] == m
            res = order_effect(a[scoring][sel], a["first"][sel], n_permutations=permutations,
                               n_resamples=resamples, seed=seed)
            per_model[str(m)] = _effect_dict(res) | {"win_rate": float(a["soft"][sel].mean())}
        adjusted = holm_adjust([v["p_value"] for v in per_model.values()])
        for v, p in zip(per_model.values(), adjusted, strict=True):
            v["p_holm"] = p
        by_dataset = {}
        for d in np.unique(a["dataset"]):
            sel = a["dataset"] == d
            res = order_effect(a[scoring][sel], a["first"][sel], strata=a["model"][sel],
                               clusters=a["instruction"][sel], n_permutations=permutations,
                               n_resamples=resamples, seed=seed)
            by_dataset[str(d)] = _effect_dict(res)
        out[scoring] = {"pooled": _effect_dict(pooled), "per_model": per_model, "by_dataset": by_dataset,
                        "models_significant_holm": sum(v["p_holm"] < 0.05 for v in per_model.values()),
                        "models_positive": sum(v["effect"] > 0 for v in per_model.values()),
                        # Is the bias bigger when the model is closer to the reference (more close calls)?
                        "kendall_effect_vs_distance_from_even": float(correlate(
                            np.array([v["effect"] for v in per_model.values()]),
                            np.array([abs(v["win_rate"] - 0.5) for v in per_model.values()]), method="kendall"))}
    out["leaderboard"] = leaderboard_shift(out["soft"]["per_model"])
    return out


def leaderboard_shift(per_model: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """How much does position move the leaderboard?

    Three counterfactual win rates per model: always shown first, always shown second, and
    exactly balanced ((first + second) / 2). The published win rate weights the two by the
    model's actual share of "first" coin flips, so a model whose coin landed "first" a bit more
    often is penalised by (share_first - 0.5) * (first - second). Computed on the judgments with
    a recovered order.
    """
    models = sorted(per_model)
    rows = []
    for m in models:
        v = per_model[m]
        share = v["n_first"] / v["n"]
        observed = share * v["mean_when_first"] + (1 - share) * v["mean_when_second"]
        balanced = 0.5 * (v["mean_when_first"] + v["mean_when_second"])
        rows.append({"model": m, "share_first": share, "observed": 100 * observed, "balanced": 100 * balanced,
                     "imbalance_shift": 100 * (observed - balanced), "when_first": 100 * v["mean_when_first"],
                     "when_second": 100 * v["mean_when_second"]})
    rows.sort(key=lambda r: -r["observed"])
    for key in ("observed", "balanced", "when_first", "when_second"):
        for rank, r in enumerate(sorted(rows, key=lambda r, k=key: -r[k]), 1):
            r[f"rank_{key}"] = rank
    flipped = [(a["model"], b["model"]) for i, a in enumerate(rows) for b in rows[i + 1:]
               if (a["observed"] - b["observed"]) * (a["balanced"] - b["balanced"]) < 0]
    col = {k: np.array([r[k] for r in rows]) for k in ("when_first", "when_second", "observed", "balanced")}
    return {
        "kendall_first_vs_second": float(correlate(col["when_first"], col["when_second"], method="kendall")),
        "kendall_observed_vs_balanced": float(correlate(col["observed"], col["balanced"], method="kendall")),
        "max_rank_change_first_vs_second": max(abs(r["rank_when_first"] - r["rank_when_second"]) for r in rows),
        "mean_first_minus_second_points": float(np.mean(col["when_first"] - col["when_second"])),
        "max_abs_imbalance_shift_points": float(np.max(np.abs(col["observed"] - col["balanced"]))),
        "pairs_flipped_observed_vs_balanced": flipped,
        "rows": rows,
    }


def length_analysis(a: dict[str, np.ndarray], *, resamples: int, seed: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    x = a["log2_chars"]
    edges = np.quantile(x, np.linspace(0, 1, LENGTH_BINS + 1))
    bins = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, LENGTH_BINS - 1)
    out["bins"] = []
    for b in range(LENGTH_BINS):
        sel = bins == b
        ci = bootstrap_ci(a["soft"][sel], clusters=a["instruction"][sel], n_resamples=resamples, seed=seed)
        out["bins"].append({"low_log2": float(edges[b]), "high_log2": float(edges[b + 1]), "n": int(sel.sum()),
                            "length_ratio_median": float(2 ** np.median(x[sel])),
                            "win_rate": ci.estimate, "ci": [ci.low, ci.high]})
    specs = {
        "none": [],
        "model": [a["model"]],
        "model+instruction": [a["model"], a["instruction"]],
    }
    for scoring in ("soft", "hard"):
        rows = {}
        for name, factors in specs.items():
            res = fixed_effects_slope(a[scoring], x, factors=factors, clusters=a["instruction"])
            rows[name] = {"slope": res.slope, "se": res.se, "ci": [res.low, res.high], "p_value": res.p_value,
                          "n_clusters": res.n_clusters}
        out[f"slope_{scoring}"] = rows
    # Robustness: words instead of characters; within each AlpacaEval source dataset; within the
    # judgments where the model was shown first or second (does length matter more in one position?).
    words = fixed_effects_slope(a["soft"], a["log2_words"], factors=[a["model"], a["instruction"]],
                                clusters=a["instruction"])
    out["slope_soft_words"] = {"slope": words.slope, "ci": [words.low, words.high], "p_value": words.p_value}
    out["slope_soft_by_dataset"] = {}
    for d in np.unique(a["dataset"]):
        sel = a["dataset"] == d
        res = fixed_effects_slope(a["soft"][sel], x[sel], factors=[a["model"][sel], a["instruction"][sel]],
                                  clusters=a["instruction"][sel])
        out["slope_soft_by_dataset"][str(d)] = {"slope": res.slope, "ci": [res.low, res.high],
                                                "p_value": res.p_value, "n": res.n, "n_clusters": res.n_clusters}
    out["slope_soft_by_position"] = {}
    for label, mask in (("model_first", a["first"]), ("model_second", ~a["first"])):
        res = fixed_effects_slope(a["soft"][mask], x[mask], factors=[a["model"][mask], a["instruction"][mask]],
                                  clusters=a["instruction"][mask])
        out["slope_soft_by_position"][label] = {"slope": res.slope, "ci": [res.low, res.high], "p_value": res.p_value}
    out["length_ratio_median_by_model"] = {
        str(m): float(2 ** np.median(x[a["model"] == m])) for m in np.unique(a["model"])}
    out["corr_model_median_length_vs_win_rate"] = float(correlate(
        np.array([np.median(x[a["model"] == m]) for m in np.unique(a["model"])]),
        np.array([a["soft"][a["model"] == m].mean() for m in np.unique(a["model"])]), method="kendall"))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data/external/alpaca_eval"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/judge_bias/results.json"))
    ap.add_argument("--permutations", type=int, default=10000)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    t0 = time.perf_counter()
    fetch(args.data_dir, args.download)
    judgments, counts = load(args.data_dir)
    known = [j for j in judgments if j.model_first is not None]
    log.info("%d judgments, display order recovered for %d", len(judgments), len(known))
    a = _arrays(known)
    results = {
        "dataset": {"name": "AlpacaEval 2.0 annotations", "commit": COMMIT, "annotator": ANNOTATOR,
                    "judge_model": "gpt-4-1106-preview", "reference": REFERENCE, "models": len(FILES),
                    "sha256": FILES, **counts, "order_recovered": len(known)},
        "randomization": randomization_checks(a),
        "position": position_analysis(a, permutations=args.permutations, resamples=args.resamples, seed=args.seed),
        "length": length_analysis(a, resamples=args.resamples, seed=args.seed),
        "settings": {"permutations": args.permutations, "resamples": args.resamples, "seed": args.seed},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "machine": platform.machine(), "processor": platform.processor()},
    }
    results["runtime_s"] = round(time.perf_counter() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    pos, ln = results["position"], results["length"]
    print(f"order recovered for {len(known)} of {counts['rows']} judgments; "
          f"model shown first for {results['randomization']['share_model_first']:.4f} of instructions")
    for s in ("soft", "hard"):
        p = pos[s]["pooled"]
        print(f"position effect ({s}): {p['effect']:+.4f} [{p['ci'][0]:+.4f}, {p['ci'][1]:+.4f}] "
              f"p={p['p_value']:.4g}; models significant after Holm: {pos[s]['models_significant_holm']}/18")
    for name, row in ln["slope_soft"].items():
        print(f"length slope (soft, FE {name}): {row['slope']:+.4f} per doubling "
              f"[{row['ci'][0]:+.4f}, {row['ci'][1]:+.4f}] p={row['p_value']:.3g}")
    print(f"wrote {args.out} in {results['runtime_s']} s")


if __name__ == "__main__":
    main()
