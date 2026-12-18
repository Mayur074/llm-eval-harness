import threading
import time

import pytest
from pydantic import ValidationError

from llmeval.models import (
    CachedClient,
    Completion,
    DiskCache,
    GenerationParams,
    MockClient,
    ModelClient,
    RateLimit,
    RateLimitedClient,
    RateLimiter,
    RateLimitError,
    RetryingClient,
    RetryPolicy,
    ServerError,
    TokenBucket,
    estimate_tokens,
    make_client,
)


class FakeClock:
    """Time that only moves when someone sleeps."""

    def __init__(self) -> None:
        self.t = 100.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def limiter(clock: FakeClock, **kw) -> RateLimiter:
    return RateLimiter(RateLimit(**kw), clock=clock, sleep=clock.sleep)


# --- config -----------------------------------------------------------------

def test_rate_limit_needs_at_least_one_limit():
    with pytest.raises(ValidationError, match="requests_per_minute and/or tokens_per_minute"):
        RateLimit()


@pytest.mark.parametrize("kw", [{"requests_per_minute": 0}, {"tokens_per_minute": -5},
                                {"requests_per_minute": 60, "burst_seconds": 0},
                                {"requests_per_minute": 60, "burst_seconds": 61},
                                {"requests_per_minute": 60, "bogus": 1}])
def test_rate_limit_rejects_bad_values(kw):
    with pytest.raises(ValidationError):
        RateLimit(**kw)


def test_estimate_tokens_counts_prompt_and_max_tokens():
    assert estimate_tokens("x" * 40, GenerationParams(max_tokens=16)) == 10 + 16
    assert estimate_tokens("x" * 41, GenerationParams(max_tokens=16)) == 11 + 16  # rounds up
    assert estimate_tokens("", GenerationParams(max_tokens=1)) == 1


# --- token bucket -------------------------------------------------------------

def test_bucket_starts_full_and_waits_for_the_deficit():
    b = TokenBucket(rate_per_s=2.0, capacity=4.0, now=0.0)
    assert b.reserve(4, now=0.0) == 0.0
    assert b.reserve(1, now=0.0) == pytest.approx(0.5)  # 1 token short at 2 tokens/s
    assert b.reserve(1, now=0.0) == pytest.approx(1.0)  # queues behind the previous reservation


def test_bucket_refills_but_never_above_capacity():
    b = TokenBucket(rate_per_s=1.0, capacity=3.0, now=0.0)
    b.reserve(3, now=0.0)
    assert b.reserve(2, now=2.0) == 0.0  # refilled 2
    assert b.reserve(3, now=1000.0) == 0.0  # long idle: back to 3, not 998
    assert b.level == pytest.approx(0.0)


def test_request_bigger_than_the_bucket_gets_a_finite_wait():
    b = TokenBucket(rate_per_s=10.0, capacity=100.0, now=0.0)
    assert b.reserve(250, now=0.0) == pytest.approx(15.0)  # 150 tokens over, at 10/s


def test_adjust_refunds_up_to_capacity_and_can_charge():
    b = TokenBucket(rate_per_s=1.0, capacity=10.0, now=0.0)
    b.reserve(8, now=0.0)
    b.adjust(5, now=0.0)
    assert b.level == pytest.approx(7.0)
    b.adjust(50, now=0.0)
    assert b.level == pytest.approx(10.0)
    b.adjust(-12, now=0.0)
    assert b.level == pytest.approx(-2.0)


@pytest.mark.parametrize("rate,cap", [(0, 1), (1, 0), (-1, 5)])
def test_bucket_rejects_nonpositive_settings(rate, cap):
    with pytest.raises(ValueError):
        TokenBucket(rate, cap, now=0.0)


# --- limiter ----------------------------------------------------------------

def test_requests_per_minute_spaces_out_calls_after_the_burst():
    clock = FakeClock()
    lim = limiter(clock, requests_per_minute=60, burst_seconds=3)  # 1/s, burst of 3
    waits = [lim.acquire() for _ in range(6)]
    assert waits[:3] == [0.0, 0.0, 0.0]
    assert waits[3:] == pytest.approx([1.0, 1.0, 1.0])
    assert clock.t - 100.0 == pytest.approx(3.0)
    assert lim.total_wait_s == pytest.approx(3.0)


def test_both_limits_apply_and_the_slower_one_wins():
    clock = FakeClock()
    # RPM allows 10/s; TPM allows 100 tokens/s with a 100-token burst
    lim = limiter(clock, requests_per_minute=600, tokens_per_minute=6000, burst_seconds=1)
    assert lim.acquire(tokens=100) == 0.0
    assert lim.acquire(tokens=50) == pytest.approx(0.5)  # tokens are the bottleneck, not requests


def test_settle_returns_unused_tokens():
    clock = FakeClock()
    lim = limiter(clock, tokens_per_minute=6000, burst_seconds=1)  # 100 tokens/s, cap 100
    lim.acquire(tokens=100)
    lim.settle(estimated=100, actual=30)
    assert lim.acquire(tokens=70) == 0.0  # the 70 unused tokens came back


def test_settle_is_a_noop_without_a_token_limit():
    lim = limiter(FakeClock(), requests_per_minute=60)
    lim.settle(estimated=10, actual=500)  # must not fail
    assert lim.tokens is None


def test_limiter_is_safe_across_threads_and_holds_the_rate():
    # Real clock: 6000 RPM = 100/s with a burst of 1, so 30 calls need about 0.29 s.
    lim = RateLimiter(RateLimit(requests_per_minute=6000, burst_seconds=0.01))
    start = time.perf_counter()
    threads = [threading.Thread(target=lambda: [lim.acquire() for _ in range(6)]) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - start
    assert elapsed >= 0.27
    assert lim.requests.level <= 1.0


# --- client wrapper -------------------------------------------------------------

class UsageClient(ModelClient):
    def __init__(self, in_tok: int, out_tok: int, fail: bool = False):
        self.name = "usage"
        self.in_tok, self.out_tok, self.fail = in_tok, out_tok, fail

    def complete(self, prompt, params=None):
        if self.fail:
            raise ServerError("boom", status=500)
        return Completion(text="ok", input_tokens=self.in_tok, output_tokens=self.out_tok)


def test_wrapper_records_the_time_it_waited():
    clock = FakeClock()
    client = RateLimitedClient(UsageClient(5, 5), limiter(clock, requests_per_minute=60, burst_seconds=1))
    assert client.complete("p").wait_s == 0.0
    assert client.complete("p").wait_s == pytest.approx(1.0)  # 1 request per second


def test_wrapper_settles_the_estimate_against_reported_usage():
    clock = FakeClock()
    lim = limiter(clock, tokens_per_minute=60_000, burst_seconds=1)  # 1000 tokens/s, cap 1000
    client = RateLimitedClient(UsageClient(5, 5), lim)
    for _ in range(2):
        client.complete("x" * 40, GenerationParams(max_tokens=100))
    # each call reserves an estimated 110 and gets 100 back once usage (10) is known
    assert lim.tokens.level == pytest.approx(1000 - 2 * 10)
    assert clock.sleeps == []


def test_wrapper_keeps_the_estimate_when_usage_is_unknown():
    clock = FakeClock()
    lim = limiter(clock, tokens_per_minute=60_000, burst_seconds=1)  # cap 1000
    client = RateLimitedClient(UsageClient(0, 0), lim)
    client.complete("x" * 400, GenerationParams(max_tokens=100))  # estimate 200
    assert lim.tokens.level == pytest.approx(800)


def test_wrapper_keeps_the_estimate_when_the_call_fails():
    clock = FakeClock()
    lim = limiter(clock, tokens_per_minute=60_000, burst_seconds=1)
    client = RateLimitedClient(UsageClient(0, 0, fail=True), lim)
    with pytest.raises(ServerError):
        client.complete("x" * 400, GenerationParams(max_tokens=100))
    assert lim.tokens.level == pytest.approx(800)


def test_every_retry_attempt_is_throttled():
    clock = FakeClock()

    class FlakyOnce(ModelClient):
        name = "flaky"
        calls = 0

        def complete(self, prompt, params=None):
            self.calls += 1
            if self.calls == 1:
                raise ServerError("503", status=503)
            return Completion(text="ok")

    lim = limiter(clock, requests_per_minute=60, burst_seconds=1)
    inner = RateLimitedClient(FlakyOnce(), lim)
    client = RetryingClient(inner, RetryPolicy(base_delay=0.0, jitter=False), sleep=clock.sleep)
    out = client.complete("p")
    assert out.text == "ok" and out.retries == 1
    assert out.wait_s == pytest.approx(1.0)  # second attempt waited a full second for the limiter


def test_cache_hits_skip_the_limiter(tmp_path):
    clock = FakeClock()
    lim = limiter(clock, requests_per_minute=60, burst_seconds=1)
    client = CachedClient(RateLimitedClient(MockClient(default="a"), lim), DiskCache(tmp_path / "c.sqlite"))
    for _ in range(5):
        client.complete("same prompt")
    assert clock.sleeps == []  # one real call, four hits, nothing throttled
    assert client.hits == 4


def test_factory_puts_the_limiter_inside_retry_and_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    client = make_client("openai:gpt-4o-mini", cache_path=tmp_path / "c.sqlite",
                         rate_limit=RateLimit(requests_per_minute=100))
    assert isinstance(client, CachedClient)
    assert isinstance(client.inner, RetryingClient)
    assert isinstance(client.inner.inner, RateLimitedClient)
    client.close()


def test_wrappers_pass_max_concurrency_through(tmp_path):
    class OneAtATime(MockClient):
        max_concurrency = 1

    lim = RateLimiter(RateLimit(requests_per_minute=10))
    stacked = CachedClient(RetryingClient(RateLimitedClient(OneAtATime(), lim)), DiskCache(tmp_path / "c.sqlite"))
    assert stacked.max_concurrency == 1


def test_failed_call_reports_the_time_it_waited():
    clock = FakeClock()
    lim = limiter(clock, requests_per_minute=60, burst_seconds=1)
    client = RateLimitedClient(UsageClient(0, 0, fail=True), lim)
    with pytest.raises(ServerError):
        client.complete("p")
    with pytest.raises(ServerError) as info:
        client.complete("p")
    assert info.value.wait_s == pytest.approx(1.0)


def test_retry_gives_up_early_on_long_retry_after_and_reports_it():
    class SlowDown(ModelClient):
        name = "slow-down"

        def complete(self, prompt, params=None):
            raise RateLimitError("429", status=429, retry_after=3600)

    client = RetryingClient(SlowDown(), RetryPolicy(max_retry_after=60), sleep=lambda s: None)
    with pytest.raises(RateLimitError) as info:
        client.complete("p")
    assert info.value.retries == 0 and info.value.wait_s == 0.0
