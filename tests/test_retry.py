import random

import pytest
from pydantic import ValidationError

from llmeval.models import (
    AuthenticationError,
    Completion,
    GenerationParams,
    ModelClient,
    RateLimitError,
    RetryingClient,
    RetryPolicy,
    ServerError,
)
from llmeval.models.errors import (
    BadRequestError,
    ModelTimeoutError,
    error_from_status,
    parse_retry_after,
)


class Scripted(ModelClient):
    """Raises the queued exceptions in order, then returns 'ok'."""

    name = "scripted"

    def __init__(self, failures):
        self.failures = list(failures)
        self.calls = 0

    def complete(self, prompt, params=None):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return Completion(text="ok")


def make(failures, **policy):
    sleeps: list[float] = []
    inner = Scripted(failures)
    client = RetryingClient(inner, RetryPolicy(**policy), sleep=sleeps.append, rng=random.Random(0))
    return client, inner, sleeps


# --- backoff schedule -------------------------------------------------------

def test_backoff_without_jitter_is_capped_exponential():
    policy = RetryPolicy(base_delay=0.5, multiplier=2, max_delay=3, jitter=False)
    rng = random.Random(0)
    assert [policy.backoff(n, rng) for n in range(1, 6)] == [0.5, 1.0, 2.0, 3.0, 3.0]


def test_full_jitter_stays_within_cap():
    policy = RetryPolicy(base_delay=1, multiplier=2, max_delay=5)
    rng = random.Random(42)
    for n in range(1, 8):
        cap = min(5, 2 ** (n - 1))
        draws = [policy.backoff(n, rng) for _ in range(200)]
        assert all(0 <= d <= cap for d in draws)
        assert max(draws) > 0.5 * cap  # actually spreads over the range


def test_backoff_rejects_zero_based_retry_number():
    with pytest.raises(ValueError):
        RetryPolicy().backoff(0, random.Random())


def test_policy_validation():
    with pytest.raises(ValidationError):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValidationError):
        RetryPolicy(multiplier=0.5)


# --- retry loop -------------------------------------------------------------

def test_retries_transient_errors_then_succeeds():
    client, inner, sleeps = make([RateLimitError("slow down"), ServerError("boom")], max_attempts=3)
    assert client.complete("hi").text == "ok"
    assert inner.calls == 3
    assert len(sleeps) == 2
    assert client.n_retries == 2


def test_gives_up_after_max_attempts_and_reraises_last_error():
    errors = [ServerError("a"), ServerError("b"), ModelTimeoutError("c")]
    client, inner, sleeps = make(errors, max_attempts=3)
    with pytest.raises(ModelTimeoutError, match="c"):
        client.complete("hi")
    assert inner.calls == 3
    assert len(sleeps) == 2  # no pointless sleep after the final attempt


def test_does_not_retry_fatal_errors():
    client, inner, sleeps = make([AuthenticationError("bad key")])
    with pytest.raises(AuthenticationError):
        client.complete("hi")
    assert inner.calls == 1 and sleeps == []


def test_does_not_retry_plain_exceptions():
    client, inner, _ = make([KeyError("bug in client")])
    with pytest.raises(KeyError):
        client.complete("hi")
    assert inner.calls == 1


def test_honors_retry_after_when_longer_than_backoff():
    client, _, sleeps = make([RateLimitError("wait", retry_after=7.0)], base_delay=0.1, max_retry_after=30)
    client.complete("hi")
    assert sleeps == [7.0]


def test_backoff_wins_when_retry_after_is_shorter():
    client, _, sleeps = make([RateLimitError("wait", retry_after=0.0)], base_delay=2, jitter=False)
    client.complete("hi")
    assert sleeps == [2.0]


def test_fails_fast_when_server_asks_for_too_long_a_wait():
    client, inner, sleeps = make([RateLimitError("daily quota", retry_after=3600)], max_retry_after=60)
    with pytest.raises(RateLimitError):
        client.complete("hi")
    assert inner.calls == 1 and sleeps == []


def test_params_are_passed_through():
    seen = []

    class Spy(ModelClient):
        name = "spy"

        def complete(self, prompt, params=None):
            seen.append(params)
            return Completion(text="x")

    params = GenerationParams(max_tokens=5)
    RetryingClient(Spy()).complete("hi", params)
    assert seen == [params]


# --- error mapping ----------------------------------------------------------

@pytest.mark.parametrize("status,cls,retryable", [
    (429, RateLimitError, True),
    (408, ModelTimeoutError, True),
    (500, ServerError, True),
    (529, ServerError, True),   # Anthropic "overloaded"
    (401, AuthenticationError, False),
    (403, AuthenticationError, False),
    (400, BadRequestError, False),
    (404, BadRequestError, False),
])
def test_error_from_status(status, cls, retryable):
    err = error_from_status(status, "msg")
    assert type(err) is cls
    assert err.retryable is retryable
    assert err.status == status


def test_parse_retry_after_variants():
    assert parse_retry_after({"Retry-After": "3"}) == 3.0
    assert parse_retry_after({"retry-after-ms": "1500", "retry-after": "9"}) == 1.5
    assert parse_retry_after({"retry-after": "-4"}) == 0.0
    assert parse_retry_after({"retry-after": "soon"}) is None
    assert parse_retry_after({}) is None
    assert parse_retry_after(None) is None


def test_parse_retry_after_http_date():
    now = 1_700_000_000.0  # 2023-11-14 22:13:20 UTC
    assert parse_retry_after({"retry-after": "Tue, 14 Nov 2023 22:13:30 GMT"}, now=now) == pytest.approx(10.0)
    # a date in the past means "go now", not a negative sleep
    assert parse_retry_after({"retry-after": "Tue, 14 Nov 2023 22:00:00 GMT"}, now=now) == 0.0
