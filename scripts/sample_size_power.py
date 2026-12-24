"""Experiment 3: how many samples does an eval need? Measured on real judge scores.

Data: AlpacaEval 2.0 annotations (https://github.com/tatsu-lab/alpaca_eval, Apache-2.0),
pinned to one commit. For each of 18 models, the weighted GPT-4 Turbo judge scored the
model's answer against the gpt4_1106_preview reference on the same 805 instructions.
The per-instruction score is the judge's probability that the model's answer is better
(`preference - 1`, in [0, 1]); its mean over the 805 instructions is the published
AlpacaEval 2.0 win rate, which the script checks to 1e-9. The discrete score is the
judge's hard verdict: 1 if preference > 1.5, 0.5 on an exact tie, 0 otherwise.

Every pair of models scored on the same instructions gives a real distribution of
paired differences. The script asks, per pair and dataset size n:

1. Is the sign-flip test's false positive rate near 5% on data shaped like this?
2. How well does the normal-approximation power formula predict the power found by
   resampling the real differences and running the test?
3. What is the smallest difference (MDE) each n can detect with 80% power?
4. How much do the judge's probabilities buy over its hard verdicts, and how much
   does pairing buy over comparing two independent win rates?

The 805 instructions are treated as the population, and each pair's observed
difference as its true difference. Run:

    python scripts/sample_size_power.py --download --out experiments/sample_size_power/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import math
import platform
import time
import urllib.request
from pathlib import Path

import numpy as np

from llmeval.stats import (
    bootstrap_ci,
    minimum_detectable_effect,
    paired_permutation_test,
    required_sample_size,
    resampled_mde,
    resampled_power,
    resampled_power_curve,
)
from llmeval.stats.distributions import normal_cdf, normal_ppf

log = logging.getLogger("sample_size_power")

COMMIT = "cd543a149df89434d8a54582c0151c0b945c3d20"
BASE_URL = f"https://raw.githubusercontent.com/tatsu-lab/alpaca_eval/{COMMIT}/results/"
ANNOTATOR = "weighted_alpaca_eval_gpt4_turbo"
FILES = {
    "Meta-Llama-3-70B-Instruct": "48cb3d6b3c9beda85ccbbd2dff2bd6ceec985f456a3a7623e8485d6515a617c5",
    "Meta-Llama-3-8B-Instruct": "b5756aa0a8887d30a6bd40bccd25c3710504b9e123ebe74f7d05720100dfe122",
    "Meta-Llama-3.1-405B-Instruct-Turbo": "4ee8a32087d50bc7d9b3f433754cba2023144894a651ac68eadd4bd922d9f44c",
    "Meta-Llama-3.1-70B-Instruct-Turbo": "7b265405ef991b377921a79d846279660f4e10fbb724c32029305e1fa7d1fafb",
    "Mistral-7B-Instruct-v0.2": "e12baf79e31f6d905349cbf256181995cf933c02e004494708713bb4bd0bc255",
    "Mixtral-8x22B-Instruct-v0.1": "94ee902126bbd76cf3a4363e934d55e237f14b24f8afe3d8322824ca5517845c",
    "Mixtral-8x7B-Instruct-v0.1": "6a1aa6703ca9aa3ef40c354f5ad74c942a1e255f10ed8ae543152bcfb4704e52",
    "Qwen2-72B-Instruct": "0296c2ffcffcc1ddf32961867638eebcb20f6d86e594ac03f72d5ca2b225eeb3",
    "claude-3-opus-20240229": "8cb27b8cd34d83d8d48fdc823bf93f12818fb49c2ee616be2ed3b0ef6028b09d",
    "claude-3-sonnet-20240229": "363d92503c18178fc2f3fe4015167b278487523112b093a7f2d6212121b3d550",
    "gemini-pro": "96a8aa1f61d9294d69d2bd8f6c3107fceb860db2e097bac62c51dedc1216ff33",
    "gpt-3.5-turbo-1106": "4558bed562144780dfcdd5ff55cafc17d76eea62eca143cfcc7ac5f3c154de10",
    "gpt-4o-2024-05-13": "f9db1a0f12d0365b534a0ba6b4741c81bbd016ccde4a7791d525c027883d5a77",
    "gpt-4o-mini-2024-07-18": "07951c3b8b530f7364715dd8eda89da137eb5836b7f0ec76b1b82ec275f8fba8",
    "gpt4_0314": "aed458cd582095e1ff89d70ea7aadb274caca7c6a264399ac9d0d93e0c07d257",
    "llama-2-7b-chat-hf": "6843496379f3c8cb30b1ee1b8ab689c2ea802d1b726eed3813030c305839de55",
    "mistral-large-2402": "37aac037d39971b36d355766aa26ce1993cba169e12de2c2ee9c319dcc256306",
    "yi-large-preview": "70b1af1e47f4a49f2dd96596d9006f357d0483a3c27dd05d0a29a104fbf93b81",
}
# Published AlpacaEval 2.0 win rates, copied from src/alpaca_eval/leaderboards/data_AlpacaEval_2/
# weighted_alpaca_eval_gpt4_turbo_leaderboard.csv, used as a load check.
PUBLISHED_WIN_RATE = {
    "Meta-Llama-3-70B-Instruct": 33.17785695886864,
    "Meta-Llama-3-8B-Instruct": 22.56990260931677,
    "Meta-Llama-3.1-405B-Instruct-Turbo": 39.10666895419877,
    "Meta-Llama-3.1-70B-Instruct-Turbo": 39.12691443804968,
    "Mistral-7B-Instruct-v0.2": 14.722772657714286,
    "Mixtral-8x22B-Instruct-v0.1": 22.21017054750302,
    "Mixtral-8x7B-Instruct-v0.1": 18.25531762637268,
    "Qwen2-72B-Instruct": 29.8527557752399,
    "claude-3-opus-20240229": 29.10526953334248,
    "claude-3-sonnet-20240229": 25.556325292273296,
    "gemini-pro": 18.177644540571432,
    "gpt-3.5-turbo-1106": 9.177964561962735,
    "gpt-4o-2024-05-13": 51.32757578249279,
    "gpt-4o-mini-2024-07-18": 44.65413862507926,
    "gpt4_0314": 22.073258928708075,
    "llama-2-7b-chat-hf": 4.961339547167702,
    "mistral-large-2402": 21.43877598137888,
    "yi-large-preview": 57.46724251946292,
}
SIZES = [50, 100, 200, 400, 805]
CI_SIZES = [25, 50, 100, 200, 400]
SKEW_BINS = [(0.0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 100.0)]  # |skewness| of the centred differences
GAP_BINS = [(0.0, 1.0), (1.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 100.0)]  # |difference| in win-rate points


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(data_dir: Path, download: bool) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for model, digest in FILES.items():
        path = data_dir / f"{model}.json"
        if not path.exists():
            if not download:
                raise SystemExit(f"{path} missing; rerun with --download")
            url = f"{BASE_URL}{model}/{ANNOTATOR}/annotations.json"
            log.info("downloading %s", url)
            urllib.request.urlretrieve(url, path)
        if sha256(path) != digest:
            raise SystemExit(f"{path} does not match the pinned sha256; upstream data changed")


def load_scores(data_dir: Path) -> tuple[list[str], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Continuous and discrete per-instruction scores, aligned on instruction text."""
    soft: dict[str, np.ndarray] = {}
    hard: dict[str, np.ndarray] = {}
    instructions: list[str] | None = None
    for model in FILES:
        rows = json.loads((data_dir / f"{model}.json").read_text())
        by_instruction = {r["instruction"]: float(r["preference"]) for r in rows}
        if len(by_instruction) != len(rows):
            raise SystemExit(f"{model}: duplicate instructions")
        if {r["generator_1"] for r in rows} != {"gpt4_1106_preview"}:
            raise SystemExit(f"{model}: unexpected reference model")
        if instructions is None:
            instructions = sorted(by_instruction)
        elif sorted(by_instruction) != instructions:
            raise SystemExit(f"{model}: instruction set differs from the other models")
        pref = np.array([by_instruction[i] for i in instructions])
        soft[model] = pref - 1.0
        hard[model] = np.where(pref > 1.5, 1.0, np.where(pref == 1.5, 0.5, 0.0))
        published = PUBLISHED_WIN_RATE[model]
        if abs(100 * soft[model].mean() - published) > 1e-9:
            raise SystemExit(f"{model}: win rate {100 * soft[model].mean():.5f} != published {published}")
    assert instructions is not None
    return instructions, soft, hard


def formula_power(delta: float, sd: float, n: int, alpha: float = 0.05) -> float:
    if sd == 0:
        return 1.0 if delta != 0 else alpha
    z = normal_ppf(1 - alpha / 2)
    k = abs(delta) * math.sqrt(n) / sd
    return normal_cdf(k - z) + normal_cdf(-k - z)


def model_summary(soft: dict[str, np.ndarray], hard: dict[str, np.ndarray], seed: int) -> list[dict]:
    out = []
    for model in sorted(soft, key=lambda m: -soft[m].mean()):
        ci = bootstrap_ci(soft[model], n_resamples=2000, seed=seed)
        ci_hard = bootstrap_ci(hard[model], n_resamples=2000, seed=seed)
        out.append({"model": model, "win_rate": float(soft[model].mean()), "ci": [ci.low, ci.high],
                    "sd": float(soft[model].std(ddof=1)), "discrete_win_rate": float(hard[model].mean()),
                    "discrete_ci": [ci_hard.low, ci_hard.high], "discrete_sd": float(hard[model].std(ddof=1))})
    return out


def ci_widths(soft: dict[str, np.ndarray], hard: dict[str, np.ndarray], models: list[str], subsets: int,
              seed: int) -> list[dict]:
    """Mean 95% CI half-width of a single model's win rate on random subsets of size n."""
    rng = np.random.default_rng(seed)
    out = []
    for model in models:
        for n in CI_SIZES:
            row: dict = {"model": model, "n": n}
            for name, scores in (("soft", soft[model]), ("hard", hard[model])):
                halves = []
                for _ in range(subsets):
                    sub = scores[rng.choice(scores.size, size=n, replace=False)]
                    ci = bootstrap_ci(sub, n_resamples=1000, seed=rng)
                    halves.append(ci.width / 2)
                row[f"{name}_halfwidth"] = float(np.mean(halves))
                row[f"{name}_formula_halfwidth"] = float(1.959964 * scores.std(ddof=1) / math.sqrt(n))
            out.append(row)
    return out


def analyse_pair(a: np.ndarray, b: np.ndarray, *, trials: int, mde_trials: int, permutations: int,
                 mde_permutations: int, seed: int) -> dict:
    """One pair of models on one scoring. Effect model "auto": shift for the judge's
    probabilities (continuous), tilt for its hard verdicts (5 levels). For hard verdicts the
    shift versions are recorded too, to show what shifting does to discrete data."""
    d = b - a
    delta, sd = float(d.mean()), float(d.std(ddof=1))
    discrete = np.unique(d).size <= 20
    full = paired_permutation_test(a, b, n_resamples=20_000, seed=seed)
    centred = d - delta
    skew = float(np.mean(centred**3) / np.std(centred) ** 3) if sd else 0.0
    row = {"delta": delta, "sd_diff": sd, "skewness": skew, "corr": float(np.corrcoef(a, b)[0, 1]),
           "share_zero_diff": float(np.mean(d == 0)),
           "unpaired_over_paired_variance": float((a.var(ddof=1) + b.var(ddof=1)) / d.var(ddof=1)) if sd else None,
           "p_full": full.p_value,
           "n80_formula": required_sample_size(delta, sd) if delta != 0 and sd > 0 else None, "by_n": []}
    for n in SIZES:
        curve = resampled_power_curve(d, n, [delta, 0.0], n_trials=trials, n_permutations=permutations,
                                      seed=seed + n)
        cell = {"n": n, "effect_model": curve[0].effect_model, "power_resampled": curve[0].power.estimate,
                "power_ci": [curve[0].power.low, curve[0].power.high],
                "power_formula": formula_power(delta, sd, n),
                "false_positive_rate": curve[1].power.estimate,
                "fpr_ci": [curve[1].power.low, curve[1].power.high],
                "mde_resampled": _mde(d, n, "auto", mde_trials, mde_permutations, seed + n + 1),
                "mde_formula": minimum_detectable_effect(sd, n)}
        if discrete:
            shifted = resampled_power(d, n, shift=0.0, effect_model="shift", n_trials=trials,
                                      n_permutations=permutations, seed=seed + n)
            cell["false_positive_rate_shift"] = shifted.power.estimate
            cell["mde_resampled_shift"] = _mde(d, n, "shift", mde_trials, mde_permutations, seed + n + 1)
        row["by_n"].append(cell)
    return row


def _mde(d: np.ndarray, n: int, model: str, trials: int, permutations: int, seed: int) -> float | None:
    try:
        return abs(resampled_mde(d, n, effect_model=model, n_trials=trials, n_permutations=permutations,
                                 tol=1e-3, seed=seed).mde)
    except ValueError as e:  # tilting cannot reach the target power at this n
        log.info("no MDE at n=%d (%s): %s", n, model, e)
        return None


def cross_pair_validation(scores: dict[str, np.ndarray], *, sizes: list[int], trials: int, permutations: int,
                          seed: int) -> dict:
    """Predict power for one real comparison from a different real pilot, and check it.

    For a baseline A and two better models B and C: treat (A, C) as the pilot and predict
    power at n for the gap of (A, B), by shifting, by tilting, and by the normal formula
    with the pilot's sd. The truth is the resampled power of (A, B)'s own differences at
    their own mean, which needs no effect model. Targets with a smaller gap than the
    pilot ("down") and a larger one ("up") are reported separately. Only targets with true
    power between 0.1 and 0.9 are kept, where the error matters.
    """
    models = sorted(scores, key=lambda m: scores[m].mean())
    methods = ("shift", "tilt", "formula")
    errors = {str(n): {way: {m: [] for m in methods} for way in ("down", "up")} for n in sizes}
    unreachable = {str(n): 0 for n in sizes}
    for k, n in enumerate(sizes):
        truth: dict[tuple[str, str], float] = {}
        for i, a in enumerate(models):
            for b in models[i + 1:]:
                d = scores[b] - scores[a]
                truth[(a, b)] = resampled_power(d, n, effect_model="shift", n_trials=trials,
                                                n_permutations=permutations, seed=seed + k).power.estimate
        for i, a in enumerate(models):
            for c in models[i + 1:]:
                pilot = scores[c] - scores[a]
                targets = [b for b in models[i + 1:] if b != c and (scores[b] - scores[a]).mean() > 0
                           and 0.1 <= truth[(a, b)] <= 0.9]
                if not targets:
                    continue
                effects = [float((scores[b] - scores[a]).mean()) for b in targets]
                sd = float(pilot.std(ddof=1))
                shifted = resampled_power_curve(pilot, n, effects, effect_model="shift", n_trials=trials,
                                                n_permutations=permutations, seed=seed + k)
                reachable = [x < float(pilot.max()) for x in effects]
                unreachable[str(n)] += reachable.count(False)
                tilt_effects = [x for x, ok in zip(effects, reachable, strict=True) if ok]
                tilted = iter(resampled_power_curve(pilot, n, tilt_effects, effect_model="tilt", n_trials=trials,
                                                    n_permutations=permutations, seed=seed + k)
                              if tilt_effects else [])
                for j, (b, x) in enumerate(zip(targets, effects, strict=True)):
                    t = truth[(a, b)]
                    way = errors[str(n)]["down" if x < pilot.mean() else "up"]
                    way["shift"].append(shifted[j].power.estimate - t)
                    way["formula"].append(formula_power(x, sd, n) - t)
                    if reachable[j]:
                        way["tilt"].append(next(tilted).power.estimate - t)
    out: dict = {}
    for n, ways in errors.items():
        out[n] = {"tilt_unreachable": unreachable[n]}
        for way, by_method in ways.items():
            out[n][way] = {"targets": len(by_method["formula"])}
            for method, e in by_method.items():
                arr = np.asarray(e)
                out[n][way][method] = {"mean_error": float(arr.mean()), "mean_abs_error": float(np.abs(arr).mean()),
                                       "p90_abs_error": float(np.quantile(np.abs(arr), 0.9)), "count": int(arr.size)}
    return out


def summarise_pairs(pairs: list[dict], scoring: str) -> dict:
    rows = [p[scoring] for p in pairs]
    by_n = {}
    for i, n in enumerate(SIZES):
        cells = [r["by_n"][i] for r in rows]
        diff = np.array([c["power_formula"] - c["power_resampled"] for c in cells])
        fpr = np.array([c["false_positive_rate"] for c in cells])
        ratio = np.array([c["mde_resampled"] / c["mde_formula"] for c in cells if c["mde_resampled"] is not None])
        mde = np.array([c["mde_resampled"] for c in cells if c["mde_resampled"] is not None])
        by_n[str(n)] = {
            "fpr_mean": float(fpr.mean()), "fpr_max": float(fpr.max()),
            "fpr_pairs_ci_above_005": int(sum(c["fpr_ci"][0] > 0.05 for c in cells)),
            "power_formula_minus_resampled_mean": float(diff.mean()),
            "power_formula_minus_resampled_max_abs": float(np.abs(diff).max()),
            "power_formula_minus_resampled_max": float(diff.max()),
            "mde_ratio_median": float(np.median(ratio)), "mde_ratio_min": float(ratio.min()),
            "mde_ratio_max": float(ratio.max()),
            "mde_resampled_median": float(np.median(mde)), "mde_resampled_min": float(mde.min()),
            "mde_resampled_max": float(mde.max()),
            "pairs_powered_80": int(sum(c["power_resampled"] >= 0.8 for c in cells)),
            "pairs_without_mde": int(sum(c["mde_resampled"] is None for c in cells)),
        }
        if "false_positive_rate_shift" in cells[0]:
            shift_fpr = np.array([c["false_positive_rate_shift"] for c in cells])
            shift_mde = np.array([c["mde_resampled_shift"] / c["mde_formula"] for c in cells
                                  if c["mde_resampled_shift"] is not None])
            by_n[str(n)].update({"fpr_shift_mean": float(shift_fpr.mean()),
                                 "mde_shift_ratio_median": float(np.median(shift_mde))})
    gaps = []
    for lo, hi in GAP_BINS:
        sel = [r for r in rows if lo <= 100 * abs(r["delta"]) < hi]
        n80 = [r["n80_formula"] for r in sel if r["n80_formula"] is not None]
        gaps.append({"gap_points": [lo, hi], "pairs": len(sel),
                     "n80_median": float(np.median(n80)) if n80 else None,
                     "significant_at_805": int(sum(r["p_full"] < 0.05 for r in sel)),
                     "powered_80_at_200": int(sum(r["by_n"][SIZES.index(200)]["power_resampled"] >= 0.8 for r in sel)),
                     "powered_80_at_805": int(sum(r["by_n"][-1]["power_resampled"] >= 0.8 for r in sel))})
    skew_bins = []
    for lo, hi in SKEW_BINS:
        sel = [r for r in rows if lo <= abs(r["skewness"]) < hi]
        skew_bins.append({"abs_skewness": [lo, hi], "pairs": len(sel),
                          "fpr_mean_by_n": {str(n): float(np.mean([r["by_n"][i]["false_positive_rate"] for r in sel]))
                                            if sel else None for i, n in enumerate(SIZES)}})
    var_ratio = [r["unpaired_over_paired_variance"] for r in rows if r["unpaired_over_paired_variance"]]
    return {"by_n": by_n, "by_gap": gaps, "fpr_by_skewness": skew_bins,
            "significant_at_805": int(sum(r["p_full"] < 0.05 for r in rows)),
            "corr_median": float(np.median([r["corr"] for r in rows])),
            "unpaired_over_paired_variance_median": float(np.median(var_ratio)),
            "unpaired_over_paired_variance_range": [float(min(var_ratio)), float(max(var_ratio))]}


def soft_vs_hard(pairs: list[dict], min_gap: float) -> dict:
    """Samples the hard verdict needs per sample of the soft score for the same power."""
    ratios = []
    for p in pairs:
        s, h = p["soft"], p["hard"]
        if abs(s["delta"]) * 100 < min_gap or h["delta"] == 0 or s["delta"] * h["delta"] < 0:
            continue
        ratios.append((h["sd_diff"] / h["delta"]) ** 2 / (s["sd_diff"] / s["delta"]) ** 2)
    r = np.array(ratios)
    return {"min_gap_points": min_gap, "pairs": int(r.size), "median": float(np.median(r)),
            "q25": float(np.quantile(r, 0.25)), "q75": float(np.quantile(r, 0.75)),
            "share_soft_better": float(np.mean(r > 1))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data/external/alpaca_eval"))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("experiments/sample_size_power/results.json"))
    ap.add_argument("--trials", type=int, default=2000, help="resampled datasets per power estimate")
    ap.add_argument("--mde-trials", type=int, default=1000)
    ap.add_argument("--permutations", type=int, default=2000, help="sign flips per test")
    ap.add_argument("--mde-permutations", type=int, default=1000)
    ap.add_argument("--validation-trials", type=int, default=1000)
    ap.add_argument("--skip-validation", action="store_true")
    ap.add_argument("--ci-subsets", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    start = time.perf_counter()
    fetch(args.data_dir, args.download)
    instructions, soft, hard = load_scores(args.data_dir)
    log.info("loaded %d models x %d instructions", len(soft), len(instructions))

    models = model_summary(soft, hard, args.seed)
    ordered = [m["model"] for m in models]
    ci_models = [ordered[0], ordered[len(ordered) // 2], ordered[-1]]
    widths = ci_widths(soft, hard, ci_models, args.ci_subsets, args.seed)

    pairs = []
    for k, (low, high) in enumerate(itertools.combinations(sorted(soft, key=lambda m: soft[m].mean()), 2)):
        entry = {"a": low, "b": high}
        for name, scores in (("soft", soft), ("hard", hard)):
            entry[name] = analyse_pair(scores[low], scores[high], trials=args.trials, mde_trials=args.mde_trials,
                                       permutations=args.permutations, mde_permutations=args.mde_permutations,
                                       seed=args.seed + 1000 * k)
        pairs.append(entry)
        if k % 25 == 0:
            log.info("pair %d: %s vs %s", k, low, high)

    validation = None
    if not args.skip_validation:
        validation = {name: cross_pair_validation(scores, sizes=[100, 200], trials=args.validation_trials,
                                                  permutations=args.mde_permutations, seed=args.seed)
                      for name, scores in (("soft", soft), ("hard", hard))}
        log.info("cross-pair validation done")

    result = {
        "dataset": {"name": "AlpacaEval 2.0 annotations", "commit": COMMIT, "annotator": ANNOTATOR,
                    "reference_model": "gpt4_1106_preview", "instructions": len(instructions),
                    "models": len(soft), "sha256": FILES},
        "settings": {"sizes": SIZES, "ci_sizes": CI_SIZES, "alpha": 0.05, "target_power": 0.8,
                     "trials": args.trials, "mde_trials": args.mde_trials, "permutations": args.permutations,
                     "mde_permutations": args.mde_permutations, "mde_tol": 1e-3,
                     "validation_trials": args.validation_trials, "ci_subsets": args.ci_subsets, "seed": args.seed,
                     "resampling": "with replacement",
                     "effect_model": "auto: shift for soft scores, tilt for hard verdicts"},
        "models": models,
        "ci_widths": widths,
        "summary": {"soft": summarise_pairs(pairs, "soft"), "hard": summarise_pairs(pairs, "hard"),
                    "soft_vs_hard_sample_ratio": [soft_vs_hard(pairs, g) for g in (1.0, 2.0, 5.0)]},
        "cross_pair_validation": validation,
        "pairs": pairs,
        "runtime_s": round(time.perf_counter() - start, 1),
        "platform": {"python": platform.python_version(), "machine": platform.machine(),
                     "numpy": np.__version__},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    log.info("wrote %s in %.0f s", args.out, result["runtime_s"])


if __name__ == "__main__":
    main()
