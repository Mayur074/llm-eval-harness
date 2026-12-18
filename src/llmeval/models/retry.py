"""Retries with capped exponential backoff and full jitter."""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from .base import Completion, GenerationParams, ModelClient
from .errors import RetryableError

log = logging.getLogger(__name__)


class RetryPolicy(BaseModel):
    """How hard to try before giving up.

    Delay before retry n (1-based) is drawn from [0, min(max_delay, base_delay * multiplier**(n-1))]
    when jitter is "full". Full jitter spreads out clients that failed at the same
    moment, so they don't all come back at once and trip the rate limit again.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_attempts: int = Field(4, ge=1)
    base_delay: float = Field(0.5, ge=0.0)
    multiplier: float = Field(2.0, ge=1.0)
    max_delay: float = Field(20.0, ge=0.0)
    jitter: bool = True
    # If the server asks us to wait longer than this, fail now instead of hanging the run.
    max_retry_after: float = Field(60.0, ge=0.0)

    def backoff(self, retry_number: int, rng: random.Random) -> float:
        if retry_number < 1:
            raise ValueError("retry_number is 1-based")
        cap = min(self.max_delay, self.base_delay * self.multiplier ** (retry_number - 1))
        return rng.uniform(0.0, cap) if self.jitter else cap


class RetryingClient(ModelClient):
    """Wraps another client and retries transient failures.

    Only `RetryableError` triggers a retry. Anything else, including plain
    Python exceptions from a buggy client, is raised immediately.
    """

    def __init__(
        self,
        inner: ModelClient,
        policy: RetryPolicy | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ):
        self.inner = inner
        self.policy = policy or RetryPolicy()
        self.name = inner.name
        self.max_concurrency = inner.max_concurrency
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._lock = threading.Lock()  # guards the counter and the shared RNG across worker threads
        self.n_retries = 0

    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion:
        slept = 0.0
        for attempt in range(1, self.policy.max_attempts + 1):
            try:
                completion = self.inner.complete(prompt, params)
            except RetryableError as e:
                give_up = attempt == self.policy.max_attempts
                if give_up:
                    log.warning("%s: giving up after %d attempts: %s", self.name, attempt, e)
                elif e.retry_after is not None and e.retry_after > self.policy.max_retry_after:
                    log.warning("%s: server asked to wait %.0fs, over the %.0fs limit",
                                self.name, e.retry_after, self.policy.max_retry_after)
                    give_up = True
                if give_up:
                    e.retries += attempt - 1
                    e.wait_s += slept
                    raise
                with self._lock:
                    delay = self.policy.backoff(attempt, self._rng)
                    self.n_retries += 1
                if e.retry_after is not None:
                    # never come back sooner than the server asked
                    delay = max(delay, e.retry_after)
                log.info("%s: %s (attempt %d/%d), retrying in %.2fs",
                         self.name, type(e).__name__, attempt, self.policy.max_attempts, delay)
                self._sleep(delay)
                slept += delay
            else:
                return completion.model_copy(update={"wait_s": completion.wait_s + slept,
                                                     "retries": completion.retries + attempt - 1})
        raise AssertionError("unreachable")  # pragma: no cover

    def close(self) -> None:
        self.inner.close()
