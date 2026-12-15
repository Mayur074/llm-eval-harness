"""Measure DiskCache overhead: cold run vs fully cached rerun of the runner.

Uses MockClient with an artificial per-call delay to stand in for an API call,
so the numbers show cache overhead, not any real provider's latency.

    python scripts/bench_cache.py --n 1000 --delay-ms 0
"""

from __future__ import annotations

import argparse
import platform
import tempfile
import time
from pathlib import Path

from llmeval import run_eval
from llmeval.models import CachedClient, Completion, DiskCache, GenerationParams, MockClient
from llmeval.types import Sample


class SlowMock(MockClient):
    def __init__(self, delay_s: float):
        super().__init__(default="answer")
        self.delay_s = delay_s

    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion:
        if self.delay_s:
            time.sleep(self.delay_s)
        return super().complete(prompt, params)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--delay-ms", type=float, default=0.0)
    args = ap.parse_args()

    samples = [Sample(id=str(i), input=f"question number {i}?", references=["answer"]) for i in range(args.n)]
    with tempfile.TemporaryDirectory() as d:
        cache = DiskCache(Path(d) / "bench.sqlite")
        client = CachedClient(SlowMock(args.delay_ms / 1000), cache)
        t0 = time.perf_counter()
        cold = run_eval(client, samples)
        t1 = time.perf_counter()
        warm = run_eval(client, samples)
        t2 = time.perf_counter()
        # WAL mode keeps recent writes in a side file, so count both
        size_kb = sum(f.stat().st_size for f in Path(d).glob("bench.sqlite*")) / 1024
        cache.close()

    assert cold.aggregates == warm.aggregates and warm.n_cached == args.n
    print(f"python {platform.python_version()} on {platform.machine()}, n={args.n}, delay={args.delay_ms}ms")
    print(f"cold run:   {t1 - t0:.3f}s  ({(t1 - t0) / args.n * 1e3:.3f} ms/sample, includes cache write)")
    print(f"cached run: {t2 - t1:.3f}s  ({(t2 - t1) / args.n * 1e3:.3f} ms/sample)")
    print(f"cache on disk (db + wal): {size_kb:.0f} KiB")


if __name__ == "__main__":
    main()
