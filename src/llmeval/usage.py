"""Latency, token and cost accounting for a run.

Two latency views are kept apart on purpose:

- `service`: how long the model took, i.e. end-to-end time minus time spent
  waiting on our side (rate limiter, retry backoff). This is the number to
  compare across providers or models.
- `end_to_end`: what the caller experienced, waits included. This is the
  number to use when sizing timeouts or estimating how long a run takes.

Both cover real model calls only. Cache hits take microseconds and would drag
the percentiles towards zero, and errored calls often fail fast (a 400) or
slow (a timeout), so they are counted separately instead.

Percentiles use linear interpolation between order statistics (numpy's
default). With fewer than about 20 calls, p95 and p99 are close to the
maximum and shouldn't be read as tail estimates.

Prices are never built in: they change often and differ by account and
region, so a stale table would print wrong costs with full confidence. Pass
them in the run config instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from .types import SampleResult


class Pricing(BaseModel):
    """USD per million tokens."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    input_per_mtok: float = Field(ge=0)
    output_per_mtok: float = Field(ge=0)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input_per_mtok + output_tokens * self.output_per_mtok) / 1_000_000


class LatencySummary(BaseModel):
    """Seconds."""

    n: int
    mean: float
    p50: float
    p95: float
    p99: float
    max: float

    @classmethod
    def from_values(cls, values: Sequence[float]) -> LatencySummary | None:
        if not values:
            return None
        arr = np.asarray(values, dtype=float)
        p50, p95, p99 = np.percentile(arr, [50, 95, 99])
        return cls(n=len(arr), mean=float(arr.mean()), p50=float(p50), p95=float(p95), p99=float(p99),
                   max=float(arr.max()))


class RunStats(BaseModel):
    """How a run went operationally, next to the scores in RunResult."""

    wall_time_s: float
    concurrency: int
    n_samples: int
    n_model_calls: int  # samples that were not served from cache, errors included
    n_errors: int
    n_retries: int
    throughput_per_s: float  # samples finished per second of wall time
    total_wait_s: float  # summed over samples, so it can exceed wall time when concurrent
    service: LatencySummary | None
    end_to_end: LatencySummary | None
    input_tokens: int  # real calls only
    output_tokens: int
    cached_input_tokens: int  # what the cache hits would have cost
    cached_output_tokens: int
    cost_usd: float | None = None  # spent on this run; None when no pricing was given
    cost_usd_uncached: float | None = None  # what the run would cost with a cold cache


def compute_stats(
    samples: Sequence[SampleResult],
    *,
    wall_time_s: float,
    concurrency: int,
    pricing: Pricing | None = None,
) -> RunStats:
    real = [s for s in samples if not s.cached]
    ok = [s for s in real if s.error is None]
    cached = [s for s in samples if s.cached]
    in_tok = sum(s.input_tokens for s in real)
    out_tok = sum(s.output_tokens for s in real)
    c_in = sum(s.input_tokens for s in cached)
    c_out = sum(s.output_tokens for s in cached)
    return RunStats(
        wall_time_s=wall_time_s,
        concurrency=concurrency,
        n_samples=len(samples),
        n_model_calls=len(real),
        n_errors=sum(1 for s in samples if s.error is not None),
        n_retries=sum(s.retries for s in samples),
        throughput_per_s=len(samples) / wall_time_s if wall_time_s > 0 else 0.0,
        total_wait_s=sum(s.wait_s for s in samples),
        service=LatencySummary.from_values([max(0.0, s.latency_s - s.wait_s) for s in ok]),
        end_to_end=LatencySummary.from_values([s.latency_s for s in ok]),
        input_tokens=in_tok,
        output_tokens=out_tok,
        cached_input_tokens=c_in,
        cached_output_tokens=c_out,
        cost_usd=pricing.cost(in_tok, out_tok) if pricing else None,
        cost_usd_uncached=pricing.cost(in_tok + c_in, out_tok + c_out) if pricing else None,
    )
