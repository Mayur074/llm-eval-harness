"""Measure how often each gate rule fails, as a function of the true drop and the suite size.

Simulated paired 0/1 scores (exact match). Baseline accuracy is `p0`. A share `q` of
samples is discordant (one system right, the other wrong), split so the candidate's
true accuracy is p0 - delta:

    P(loss) = (q + delta) / 2     baseline right, candidate wrong
    P(win)  = (q - delta) / 2     baseline wrong, candidate right

Every trial runs the real `gate_scores` with two rules on the same data:
    no_significant_drop, margin 0     -> how often it FAILS (false fails at delta = 0, detection above)
    non_inferior, margin `--margin`   -> how often it PASSES (should be high at delta = 0, <= alpha at
                                         delta = margin)

For comparison, the last column is the non-inferiority check the gate's first version used:
pass when the lower bound of a one-sided (1 - alpha) paired BCa bootstrap CI is above -margin.
The gate now uses the one-sided sign-flip test on d + margin instead (see gate.py), because
this simulation showed the bootstrap version passing too often at small n.

    python scripts/simulate_gate.py --trials 1000 --out experiments/gate_operating_characteristics/results.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from llmeval.gate import GatePolicy, gate_scores
from llmeval.stats import paired_bootstrap_ci


def simulate_pair(n: int, p0: float, q: float, delta: float, rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    p_loss, p_win = (q + delta) / 2, (q - delta) / 2
    p_both = p0 - p_loss
    if min(p_loss, p_win, p_both, 1 - p0 - p_win) < 0:
        raise ValueError(f"impossible setting p0={p0}, q={q}, delta={delta}")
    kind = rng.choice(4, size=n, p=[p_loss, p_win, p_both, 1 - p0 - p_win])
    base = np.isin(kind, (0, 2)).astype(float)  # loss or both right
    cand = np.isin(kind, (1, 2)).astype(float)  # win or both right
    return base, cand


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trials", type=int, default=1000)
    p.add_argument("--sizes", type=int, nargs="+", default=[50, 200, 1000])
    p.add_argument("--deltas", type=float, nargs="+", default=[0.0, 0.01, 0.02, 0.03, 0.05, 0.08])
    p.add_argument("--p0", type=float, default=0.85)
    p.add_argument("--q", type=float, default=0.10, help="discordance rate between the two systems")
    p.add_argument("--margin", type=float, default=0.03, help="non_inferior margin")
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    policy = GatePolicy.model_validate({
        "alpha": args.alpha, "n_resamples": 2000, "n_permutations": 2000,
        "metrics": {"drop": {"rule": "no_significant_drop", "margin": 0.0},
                    "noninf": {"rule": "non_inferior", "margin": args.margin}},
    })
    rng = np.random.default_rng(args.seed)
    rows = []
    t0 = time.perf_counter()
    print(f"p0 {args.p0}, discordance {args.q}, alpha {args.alpha}, non_inferior margin {args.margin}, "
          f"{args.trials} trials per cell")
    print(f"{'n':>6}{'delta':>7}{'drop: fail rate':>17}{'predicted':>11}{'noninf: pass rate':>19}"
          f"{'bootstrap NI pass':>19}")
    for n in args.sizes:
        for delta in args.deltas:
            fails = passes = bootstrap_passes = 0
            predicted = []
            for _ in range(args.trials):
                base, cand = simulate_pair(n, args.p0, args.q, delta, rng)
                drop, noninf = gate_scores({"drop": base.tolist(), "noninf": base.tolist()},
                                           {"drop": cand.tolist(), "noninf": cand.tolist()}, policy)
                fails += not drop.passed
                passes += noninf.passed
                lower = paired_bootstrap_ci(base, cand, confidence=1 - 2 * args.alpha, n_resamples=2000).low
                bootstrap_passes += lower > -args.margin
                if drop.detectable_drop is not None:
                    predicted.append(drop.detectable_drop)
            fail_rate, pass_rate = fails / args.trials, passes / args.trials
            bootstrap_rate = bootstrap_passes / args.trials
            mde = float(np.median(predicted)) if predicted else None
            rows.append({"n": n, "delta": delta, "drop_fail_rate": fail_rate, "noninf_pass_rate": pass_rate,
                         "bootstrap_noninf_pass_rate": bootstrap_rate,
                         "median_detectable_drop": mde, "trials": args.trials})
            print(f"{n:>6}{delta:>7.2f}{fail_rate:>17.3f}{mde if mde is not None else float('nan'):>11.3f}"
                  f"{pass_rate:>19.3f}{bootstrap_rate:>19.3f}", flush=True)
    elapsed = time.perf_counter() - t0
    print(f"{elapsed:.0f} s")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({
            "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "monte_carlo_se_at_0.5": 0.5 / args.trials**0.5,
            "rows": rows, "seconds": round(elapsed, 1),
            "python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
        }, indent=2) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
