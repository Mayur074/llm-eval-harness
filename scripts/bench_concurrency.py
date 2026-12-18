"""Measure what concurrency and client-side rate limiting do to a run.

The model is simulated (no network, no keys): each call sleeps for a
log-normally distributed time, which is roughly the shape of real API
latency. Part 2 adds a simulated server that enforces a requests-per-second
limit and answers 429 when it is exceeded, to compare "let the retry loop
deal with 429s" against "throttle on our side".

    python scripts/bench_concurrency.py --n 200 --seed 0

Everything here is wall-clock time on the machine running the script, so
results depend on it. The simulated latencies are not real provider numbers.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import platform
import random
import threading
import time

from llmeval import run_eval
from llmeval.models import (
    Completion,
    ModelClient,
    RateLimit,
    RateLimitedClient,
    RateLimiter,
    RateLimitError,
    RetryingClient,
    RetryPolicy,
)
from llmeval.types import Sample


class SimulatedModel(ModelClient):
    """Sleeps for a log-normal time per call. Thread-safe."""

    def __init__(self, median_s: float, sigma: float, seed: int):
        self.name = "simulated"
        self.mu = math.log(median_s)
        self.sigma = sigma
        self.rng = random.Random(seed)
        self.lock = threading.Lock()

    def complete(self, prompt, params=None):
        with self.lock:
            pause = self.rng.lognormvariate(self.mu, self.sigma)
        time.sleep(pause)
        return Completion(text="ok", input_tokens=20, output_tokens=5)


class SimulatedServer(ModelClient):
    """Puts a strict per-second request limit in front of a model, like a provider's RPM limit."""

    def __init__(self, inner: ModelClient, rps: float, burst: float):
        self.name = inner.name
        self.inner = inner
        self.rps, self.burst = rps, burst
        self.level = burst
        self.t = time.monotonic()
        self.lock = threading.Lock()
        self.rejected = 0

    def complete(self, prompt, params=None):
        with self.lock:
            now = time.monotonic()
            self.level = min(self.burst, self.level + (now - self.t) * self.rps)
            self.t = now
            allowed = self.level >= 1
            if allowed:
                self.level -= 1
            else:
                self.rejected += 1
        if not allowed:
            time.sleep(0.005)  # a 429 still costs a round trip
            raise RateLimitError("429 Too Many Requests", status=429)
        return self.inner.complete(prompt, params)


def samples(n: int) -> list[Sample]:
    return [Sample(id=str(i), input=f"q{i}", references=["ok"]) for i in range(n)]


def part1(n: int, seed: int, median: float, sigma: float, levels: list[int]) -> list[dict]:
    rows = []
    base = None
    for c in levels:
        res = run_eval(SimulatedModel(median, sigma, seed), samples(n), metrics=["exact_match"], concurrency=c)
        st = res.stats
        base = base or st.wall_time_s
        rows.append({
            "concurrency": c,
            "wall_s": round(st.wall_time_s, 3),
            "samples_per_s": round(st.throughput_per_s, 1),
            "speedup": round(base / st.wall_time_s, 2),
            "p50_ms": round(st.service.p50 * 1000, 1),
            "p95_ms": round(st.service.p95 * 1000, 1),
        })
        print(rows[-1], flush=True)
    return rows


def part2(n: int, seed: int, median: float, sigma: float, rps: float, concurrency: int) -> list[dict]:
    rows = []
    for mode in ("retry only", "client limiter + retry"):
        server = SimulatedServer(SimulatedModel(median, sigma, seed), rps=rps, burst=max(1.0, rps / 4))
        client: ModelClient = server
        if mode != "retry only":
            client = RateLimitedClient(server, RateLimiter(RateLimit(requests_per_minute=rps * 60 * 0.95,
                                                                     burst_seconds=0.25)))
        client = RetryingClient(client, RetryPolicy(), rng=random.Random(seed))
        res = run_eval(client, samples(n), metrics=["exact_match"], concurrency=concurrency)
        st = res.stats
        rows.append({
            "mode": mode,
            "wall_s": round(st.wall_time_s, 2),
            "samples_per_s": round(st.throughput_per_s, 1),
            "http_429s": server.rejected,
            "retries": st.n_retries,
            "failed_samples": st.n_errors,
            "e2e_p95_ms": round(st.end_to_end.p95 * 1000, 0) if st.end_to_end else None,
        })
        print(rows[-1], flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--median-ms", type=float, default=50.0)
    ap.add_argument("--sigma", type=float, default=0.5)
    ap.add_argument("--levels", default="1,2,4,8,16,32,64")
    ap.add_argument("--rps", type=float, default=20.0, help="server limit for part 2")
    ap.add_argument("--part2-concurrency", type=int, default=32)
    ap.add_argument("--json", help="also write results to this file")
    args = ap.parse_args()
    logging.getLogger("llmeval").setLevel(logging.ERROR)  # part 2 gives up on samples by design

    print(f"python {platform.python_version()}, {platform.machine()}, n={args.n}, seed={args.seed}, "
          f"latency lognormal(median {args.median_ms} ms, sigma {args.sigma})")
    print("part 1: concurrency vs wall time")
    p1 = part1(args.n, args.seed, args.median_ms / 1000, args.sigma, [int(x) for x in args.levels.split(",")])
    print(f"part 2: server allows {args.rps} req/s, concurrency {args.part2_concurrency}")
    p2 = part2(args.n, args.seed, args.median_ms / 1000, args.sigma, args.rps, args.part2_concurrency)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"args": vars(args), "concurrency": p1, "rate_limit": p2}, f, indent=2)


if __name__ == "__main__":
    main()
