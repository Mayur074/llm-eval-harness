"""Check that llmeval.stats does what it claims, by simulation.

Three checks, each on score distributions shaped like eval results (0/1 accuracy,
token F1 with spikes at 0 and 1, a skewed 1 to 5 judge score):

1. Coverage: how often does a nominal 95% bootstrap CI (BCa, percentile) contain the
   true mean? Compared with the textbook normal interval, mean +/- 1.96 * sd / sqrt(n).
2. Size: how often does the paired permutation test reject at alpha = 0.05 when the
   two systems are equally good? Should be at most 5%.
3. Power: if the true difference equals the minimum detectable effect from
   `llmeval.stats.minimum_detectable_effect`, does the permutation test find it 80% of
   the time, as the normal approximation promises?

All data here is simulated; the point is to validate the tools, not to measure a model.

    python scripts/check_stats_calibration.py --trials 1000 --out experiments/stats_calibration/results.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import platform
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from llmeval.stats import bootstrap_ci, is_binary, minimum_detectable_effect, paired_permutation_test, wilson_ci
from llmeval.stats.distributions import normal_ppf

log = logging.getLogger("calibration")

Sampler = Callable[[np.random.Generator, int], np.ndarray]


def _f1_like(rng: np.random.Generator, n: int) -> np.ndarray:
    # 40% exact hits, 30% total misses, 30% partial overlap
    kind = rng.choice(3, size=n, p=[0.4, 0.3, 0.3])
    return np.where(kind == 0, 1.0, np.where(kind == 1, 0.0, rng.beta(2, 2, size=n)))


JUDGE_LEVELS = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
JUDGE_PROBS = np.array([0.05, 0.05, 0.10, 0.30, 0.50])

# name -> (sampler, true mean)
DISTRIBUTIONS: dict[str, tuple[Sampler, float]] = {
    "accuracy_p0.5": (lambda rng, n: rng.binomial(1, 0.5, n).astype(float), 0.5),
    "accuracy_p0.9": (lambda rng, n: rng.binomial(1, 0.9, n).astype(float), 0.9),
    "f1_like": (_f1_like, 0.4 + 0.3 * 0.5),
    "judge_1to5_skewed": (lambda rng, n: rng.choice(JUDGE_LEVELS, size=n, p=JUDGE_PROBS),
                          float(JUDGE_LEVELS @ JUDGE_PROBS)),
}


def coverage(trials: int, sizes: list[int], n_resamples: int, seed: int) -> dict[str, dict[str, dict[str, float]]]:
    z = normal_ppf(0.975)
    out: dict[str, dict[str, dict[str, float]]] = {}
    for name, (sample, truth) in DISTRIBUTIONS.items():
        out[name] = {}
        for n in sizes:
            rng = np.random.default_rng([seed, n])
            binary = name.startswith("accuracy")
            hits = {"bca": 0, "percentile": 0, "normal": 0, **({"wilson": 0} if binary else {})}
            widths: dict[str, list[float]] = {k: [] for k in hits}
            for t in range(trials):
                x = sample(rng, n)
                for method in ("bca", "percentile"):
                    ci = bootstrap_ci(x, method=method, n_resamples=n_resamples, seed=[seed, n, t])
                    hits[method] += ci.low <= truth <= ci.high
                    widths[method].append(ci.width)
                half = z * x.std(ddof=1) / math.sqrt(n)
                hits["normal"] += x.mean() - half <= truth <= x.mean() + half
                widths["normal"].append(2 * half)
                if binary:
                    assert is_binary(x)
                    w = wilson_ci(int(x.sum()), n)
                    hits["wilson"] += w.low <= truth <= w.high
                    widths["wilson"].append(w.width)
            out[name][str(n)] = {**{f"coverage_{k}": v / trials for k, v in hits.items()},
                                 **{f"mean_width_{k}": float(np.mean(v)) for k, v in widths.items()}}
            row = out[name][str(n)]
            log.info("%-18s n=%-4d coverage  bca %.3f  percentile %.3f  normal %.3f%s", name, n,
                     row["coverage_bca"], row["coverage_percentile"], row["coverage_normal"],
                     f"  wilson {row['coverage_wilson']:.3f}" if binary else "")
    return out


def _paired_binary(rng: np.random.Generator, n: int, p_correct: np.ndarray, delta: float) -> tuple[np.ndarray, ...]:
    """Two systems on n questions of varying difficulty. B is better by `delta` on average."""
    p = rng.choice(p_correct, size=n)
    a = rng.random(n) < p
    b = rng.random(n) < np.clip(p + delta, 0, 1)
    return a.astype(float), b.astype(float)


def size_check(trials: int, sizes: list[int], n_permutations: int, seed: int) -> dict[str, float]:
    # Question difficulty spread: some easy, some hard, so A and B are correlated, as real systems are.
    difficulty = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 0.95])
    out = {}
    for n in sizes:
        rng = np.random.default_rng([seed, 1, n])
        rejections = 0
        for t in range(trials):
            a, b = _paired_binary(rng, n, difficulty, 0.0)
            rejections += paired_permutation_test(a, b, n_resamples=n_permutations, seed=[seed, t]).p_value < 0.05
        out[str(n)] = rejections / trials
        log.info("size     n=%-4d rejection rate under the null %.3f (nominal 0.05)", n, out[str(n)])
    return out


def power_check(trials: int, sizes: list[int], n_permutations: int, seed: int,
                discordance: float = 0.3) -> dict[str, dict[str, float]]:
    """Paired 0/1 differences with discordance q: P(d=+1) = (q + delta) / 2, P(d=-1) = (q - delta) / 2.

    delta is set to the MDE for n, which depends on sd = sqrt(q - delta^2), so it is solved for.
    """
    k = normal_ppf(0.975) + normal_ppf(0.8)
    out = {}
    for n in sizes:
        delta = math.sqrt(k * k * discordance / n / (1 + k * k / n))
        sd = math.sqrt(discordance - delta * delta)
        assert abs(minimum_detectable_effect(sd, n) - delta) < 1e-9
        probs = [(discordance - delta) / 2, 1 - discordance, (discordance + delta) / 2]
        rng = np.random.default_rng([seed, 2, n])
        found = 0
        for t in range(trials):
            d = rng.choice([-1.0, 0.0, 1.0], size=n, p=probs)
            found += paired_permutation_test(np.zeros(n), d, n_resamples=n_permutations, seed=[seed, t]).p_value < 0.05
        out[str(n)] = {"mde": delta, "sd_diff": sd, "simulated_power": found / trials}
        log.info("power    n=%-4d MDE %.4f  simulated power %.3f (target 0.80)", n, delta, found / trials)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--sizes", type=int, nargs="+", default=[10, 30, 100, 500])
    ap.add_argument("--n-resamples", type=int, default=1000, help="bootstrap draws per CI")
    ap.add_argument("--n-permutations", type=int, default=1000, help="sign flips per test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    t0 = time.perf_counter()
    result = {
        "coverage": coverage(args.trials, args.sizes, args.n_resamples, args.seed),
        "permutation_size": size_check(args.trials, [20, 50, 200], args.n_permutations, args.seed),
        "permutation_power_at_mde": power_check(args.trials, [30, 100, 500], args.n_permutations, args.seed),
    }
    elapsed = time.perf_counter() - t0
    log.info("done in %.0fs", elapsed)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "command": "python scripts/check_stats_calibration.py " + " ".join(
                f"--{k.replace('_', '-')} {' '.join(map(str, v)) if isinstance(v, list) else v}"
                for k, v in vars(args).items() if k != "out"),
            "settings": {k: v for k, v in vars(args).items() if k != "out"},
            "monte_carlo_se_at_0.95": math.sqrt(0.95 * 0.05 / args.trials),
            "runtime_s": round(elapsed, 1),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "results": result,
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
