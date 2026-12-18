"""Client-side rate limiting with token buckets.

Providers limit both requests per minute (RPM) and tokens per minute (TPM).
Hitting either gives a 429, and the retry loop then backs off, which works
but wastes calls and makes latency numbers noisy. Throttling on our side
keeps a concurrent run just under the limits instead.

Each limit is a token bucket: it holds up to `capacity` units and refills at
`rate` units per second. A request takes what it needs. When there isn't
enough, the request reserves the units anyway (the level goes negative) and
sleeps until the refill would have covered it. Reserving instead of polling
means waiters are served in arrival order with no busy loop, and a request
larger than the whole bucket (a long prompt under a small TPM limit) still
gets through after a finite wait instead of blocking forever.

The TPM cost of a request isn't known until it finishes, so it is estimated
up front (prompt characters / 4 plus max_tokens, the same way OpenAI counts
max_tokens against the limit) and corrected afterwards from the reported
usage: unused tokens go back in the bucket, extra tokens are charged.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .base import Completion, GenerationParams, ModelClient
from .errors import ModelError

CHARS_PER_TOKEN = 4  # rough average for English text with BPE tokenizers


def estimate_tokens(prompt: str, params: GenerationParams) -> int:
    """Upper-ish estimate of the tokens a request will count against a TPM limit."""
    return math.ceil(len(prompt) / CHARS_PER_TOKEN) + params.max_tokens


class RateLimit(BaseModel):
    """Limits to stay under. Either one can be left out.

    `burst_seconds` sets how much unused capacity can build up: with 600 RPM
    and the default 10 s, up to 100 requests can go out at once after an idle
    period. Providers enforce limits over windows shorter than a minute, so a
    full minute of burst tends to trip them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    requests_per_minute: float | None = Field(None, gt=0)
    tokens_per_minute: float | None = Field(None, gt=0)
    burst_seconds: float = Field(10.0, gt=0, le=60)

    @model_validator(mode="after")
    def _at_least_one(self) -> RateLimit:
        if self.requests_per_minute is None and self.tokens_per_minute is None:
            raise ValueError("set requests_per_minute and/or tokens_per_minute")
        return self


class TokenBucket:
    """A single bucket. Not thread-safe on its own; RateLimiter holds the lock."""

    def __init__(self, rate_per_s: float, capacity: float, now: float):
        if rate_per_s <= 0 or capacity <= 0:
            raise ValueError("rate and capacity must be positive")
        self.rate = rate_per_s
        self.capacity = capacity
        self.level = capacity  # start full
        self._t = now

    def _refill(self, now: float) -> None:
        self.level = min(self.capacity, self.level + (now - self._t) * self.rate)
        self._t = now

    def reserve(self, amount: float, now: float) -> float:
        """Take `amount` now and return how long the caller must wait before using it."""
        self._refill(now)
        self.level -= amount
        return max(0.0, -self.level / self.rate)

    def adjust(self, delta: float, now: float) -> None:
        """Give back (delta > 0) or charge extra (delta < 0) after the fact."""
        self._refill(now)
        self.level = min(self.capacity, self.level + delta)


class RateLimiter:
    """RPM and TPM buckets behind one lock, shared by all worker threads."""

    def __init__(
        self,
        limit: RateLimit,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.limit = limit
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        now = clock()
        self.requests = self._bucket(limit.requests_per_minute, limit.burst_seconds, now, floor=1.0)
        self.tokens = self._bucket(limit.tokens_per_minute, limit.burst_seconds, now, floor=1.0)
        self.total_wait_s = 0.0

    @staticmethod
    def _bucket(per_minute: float | None, burst_s: float, now: float, floor: float) -> TokenBucket | None:
        if per_minute is None:
            return None
        rate = per_minute / 60.0
        return TokenBucket(rate, max(floor, rate * burst_s), now)

    def acquire(self, tokens: int = 0) -> float:
        """Block until one request using `tokens` may start. Returns the seconds waited."""
        with self._lock:
            now = self._clock()
            wait = 0.0
            if self.requests is not None:
                wait = max(wait, self.requests.reserve(1, now))
            if self.tokens is not None and tokens > 0:
                wait = max(wait, self.tokens.reserve(tokens, now))
            self.total_wait_s += wait
        if wait > 0:
            self._sleep(wait)
        return wait

    def settle(self, estimated: int, actual: int) -> None:
        """Correct the token bucket once the real usage is known."""
        if self.tokens is None or estimated == actual:
            return
        with self._lock:
            self.tokens.adjust(estimated - actual, self._clock())


class RateLimitedClient(ModelClient):
    """Waits for the limiter before every call to `inner`.

    Sits inside the retry wrapper, so every retry attempt is throttled too
    (each attempt counts against the provider's limits), and inside the
    cache, so cache hits never wait.
    """

    def __init__(self, inner: ModelClient, limiter: RateLimiter):
        self.inner = inner
        self.limiter = limiter
        self.name = inner.name
        self.max_concurrency = inner.max_concurrency

    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion:
        params = params or GenerationParams()
        estimate = estimate_tokens(prompt, params) if self.limiter.tokens is not None else 0
        waited = self.limiter.acquire(estimate)
        try:
            completion = self.inner.complete(prompt, params)
        except ModelError as e:
            # The estimate stays charged: the provider may well have counted the failed call.
            e.wait_s += waited
            raise
        used = completion.input_tokens + completion.output_tokens
        if estimate and used:  # backends that don't report usage keep the estimate
            self.limiter.settle(estimate, used)
        return completion.model_copy(update={"wait_s": completion.wait_s + waited})

    def close(self) -> None:
        self.inner.close()
