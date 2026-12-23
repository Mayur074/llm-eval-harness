"""Write the synthetic arithmetic dataset used by the CI regression gate.

    python scripts/make_arithmetic_dataset.py --n 200 --seed 0 --out data/samples/arithmetic_200.jsonl

Two-digit addition and subtraction. Each row is tagged with its operation and
whether the ones digits carry (addition) or borrow (subtraction), so reports
can break results down by them. The data is synthetic on purpose: the gate
suite tests the harness (scoring, pairing, the gate's statistics), and a
synthetic set with a simulated model makes every number reproducible offline.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def make_rows(n: int, seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed)
    rows, seen = [], set()
    while len(rows) < n:
        a, b, op = rng.randint(10, 99), rng.randint(10, 99), rng.choice("+-")
        if (a, op, b) in seen:
            continue
        seen.add((a, op, b))
        value = a + b if op == "+" else a - b
        regroup = (a % 10 + b % 10 >= 10) if op == "+" else (a % 10 < b % 10)
        rows.append({"id": f"arith-{len(rows) + 1:03d}", "question": f"What is {a} {op} {b}?",
                     "answer": str(value),
                     "metadata": {"op": "add" if op == "+" else "subtract", "regroup": regroup}})
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("data/samples/arithmetic_200.jsonl"))
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in make_rows(args.n, args.seed):
            f.write(json.dumps(row) + "\n")
    print(f"wrote {args.n} rows to {args.out}")


if __name__ == "__main__":
    main()
