import asyncio
import random
import threading
import time

import pytest

from llmeval import Pricing, arun_eval, run_eval
from llmeval.models import (
    CachedClient,
    Completion,
    DiskCache,
    GenerationParams,
    MockClient,
    ModelClient,
    RetryingClient,
    RetryPolicy,
    ServerError,
)
from llmeval.runner import effective_concurrency, generate
from llmeval.types import Sample

SAMPLES = [Sample(id=f"s{i}", input=f"q{i}", references=[f"a{i}"]) for i in range(24)]


class SlowClient(ModelClient):
    """Answers correctly for even ids after a random delay, and tracks how many calls overlap."""

    def __init__(self, delay: float = 0.02, jitter: float = 0.02, seed: int = 0, fail_on: set[str] | None = None):
        self.name = "slow"
        self.delay, self.jitter = delay, jitter
        self.rng = random.Random(seed)
        self.fail_on = fail_on or set()
        self.lock = threading.Lock()
        self.in_flight = 0
        self.peak = 0
        self.calls = 0

    def complete(self, prompt, params=None):
        with self.lock:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            self.calls += 1
            pause = self.delay + self.rng.uniform(0, self.jitter)
        try:
            time.sleep(pause)
            if prompt in self.fail_on:
                raise ServerError("fails", status=500)
            i = int(prompt[1:])
            text = f"a{i}" if i % 2 == 0 else "wrong"
            return Completion(text=text, input_tokens=10, output_tokens=2)
        finally:
            with self.lock:
                self.in_flight -= 1


def test_outputs_come_back_in_sample_order():
    preds = generate(SlowClient(), SAMPLES, concurrency=8)
    assert [p.sample_id for p in preds] == [s.id for s in SAMPLES]
    assert preds[2].output == "a2" and preds[3].output == "wrong"


def test_never_more_calls_in_flight_than_the_limit():
    model = SlowClient(delay=0.01)
    generate(model, SAMPLES, concurrency=5)
    assert model.peak <= 5
    assert model.peak >= 2  # and it really did run in parallel
    assert model.calls == len(SAMPLES)


def test_concurrency_cuts_wall_time():
    samples = SAMPLES[:16]
    t0 = time.perf_counter()
    generate(SlowClient(delay=0.05, jitter=0.0), samples, concurrency=1)
    sequential = time.perf_counter() - t0
    t0 = time.perf_counter()
    generate(SlowClient(delay=0.05, jitter=0.0), samples, concurrency=8)
    parallel = time.perf_counter() - t0
    assert sequential >= 0.75
    assert parallel < sequential / 3  # ideal is 1/8; leave room for a slow CI box


def test_scores_match_between_sequential_and_concurrent_runs():
    a = run_eval(SlowClient(delay=0.0, jitter=0.005), SAMPLES, concurrency=1)
    b = run_eval(SlowClient(delay=0.0, jitter=0.005, seed=1), SAMPLES, concurrency=8)
    assert a.aggregates == b.aggregates == {"exact_match": 0.5, "f1": 0.5}
    assert [s.output for s in a.samples] == [s.output for s in b.samples]


def test_one_failing_sample_does_not_affect_the_others():
    model = SlowClient(delay=0.0, jitter=0.005, fail_on={"q4", "q7"})
    result = run_eval(model, SAMPLES, concurrency=6)
    errored = {s.sample_id for s in result.samples if s.error}
    assert errored == {"s4", "s7"}
    assert result.n_errors == 2
    # s4 would have been right; as an error it scores 0
    assert result.aggregates["exact_match"] == pytest.approx(11 / 24)


@pytest.mark.parametrize("bad", [0, -1, 1.5, True, "4"])
def test_concurrency_must_be_a_positive_int(bad):
    with pytest.raises(ValueError, match="positive integer"):
        effective_concurrency(MockClient(), bad, 10)


def test_effective_concurrency_respects_model_cap_and_sample_count():
    class Single(MockClient):
        max_concurrency = 1

    assert effective_concurrency(MockClient(), 16, 3) == 3
    assert effective_concurrency(MockClient(), 16, 0) == 1
    assert effective_concurrency(Single(), 16, 100) == 1


def test_model_cap_is_honoured_by_the_runner():
    model = SlowClient(delay=0.005, jitter=0.0)
    model.max_concurrency = 2
    result = run_eval(model, SAMPLES[:8], concurrency=8)
    assert model.peak <= 2
    assert result.stats.concurrency == 2


def test_progress_is_reported_once_per_sample():
    seen: list[tuple[int, int]] = []
    generate(SlowClient(delay=0.0, jitter=0.005), SAMPLES[:10], concurrency=4,
             progress=lambda done, total: seen.append((done, total)))
    assert seen == [(i, 10) for i in range(1, 11)]


class Interrupt(BaseException):
    """Stands in for KeyboardInterrupt without upsetting pytest."""


def test_interrupt_cancels_calls_that_have_not_started():
    model = SlowClient(delay=0.05, jitter=0.0)

    def stop(done, total):
        raise Interrupt

    with pytest.raises(Interrupt):
        generate(model, SAMPLES, concurrency=2, progress=stop)
    # Only the calls already running when the first one finished got to complete.
    assert model.calls <= 4
    assert model.in_flight == 0  # no worker left running


def test_stats_count_calls_retries_tokens_and_cost(tmp_path):
    class FlakyFirst(ModelClient):
        name = "flaky"

        def __init__(self):
            self.seen: set[str] = set()
            self.lock = threading.Lock()

        def complete(self, prompt, params=None):
            with self.lock:
                first = prompt not in self.seen
                self.seen.add(prompt)
            if first and prompt == "q0":
                raise ServerError("503", status=503)
            return Completion(text="x", input_tokens=100, output_tokens=10)

    retrying = RetryingClient(FlakyFirst(), RetryPolicy(base_delay=0.0, jitter=False), sleep=lambda s: None)
    client = CachedClient(retrying, DiskCache(tmp_path / "c.sqlite"))
    samples = SAMPLES[:4]
    pricing = Pricing(input_per_mtok=1.0, output_per_mtok=10.0)

    cold = run_eval(client, samples, concurrency=4, pricing=pricing).stats
    assert cold.n_model_calls == 4 and cold.n_retries == 1
    assert cold.input_tokens == 400 and cold.output_tokens == 40
    assert cold.cost_usd == pytest.approx((400 * 1 + 40 * 10) / 1e6)
    assert cold.service is not None and cold.service.n == 4

    warm = run_eval(client, samples, concurrency=4, pricing=pricing).stats
    assert warm.n_model_calls == 0 and warm.n_retries == 0
    assert warm.cost_usd == 0.0
    assert warm.cost_usd_uncached == pytest.approx(cold.cost_usd)
    assert warm.service is None  # cache hits are not model latency


def test_no_pricing_means_no_cost():
    stats = run_eval(MockClient(default="a"), SAMPLES[:2]).stats
    assert stats.cost_usd is None and stats.cost_usd_uncached is None


def test_arun_eval_keeps_the_event_loop_free():
    async def main():
        ticks = 0

        async def ticker():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.005)
                ticks += 1

        t = asyncio.create_task(ticker())
        result = await arun_eval(SlowClient(delay=0.02, jitter=0.0), SAMPLES[:8], concurrency=1)
        t.cancel()
        return result, ticks

    result, ticks = asyncio.run(main())
    assert result.aggregates["exact_match"] == 0.5
    assert ticks >= 5  # the loop kept running while about 0.16 s of model calls happened


def test_arun_eval_accepts_a_generator():
    async def main():
        return await arun_eval(MockClient(default="a0"), (s for s in SAMPLES[:3]),
                               params=GenerationParams(max_tokens=4), concurrency=2)

    result = asyncio.run(main())
    assert len(result.samples) == 3


def test_retries_and_waits_of_failed_samples_are_counted():
    class AlwaysBusy(ModelClient):
        name = "busy"

        def complete(self, prompt, params=None):
            raise ServerError("503", status=503)

    policy = RetryPolicy(max_attempts=3, base_delay=0.5, jitter=False)
    client = RetryingClient(AlwaysBusy(), policy, sleep=lambda s: None)
    result = run_eval(client, SAMPLES[:2], concurrency=2)
    assert result.n_errors == 2
    assert [s.retries for s in result.samples] == [2, 2]
    assert [s.wait_s for s in result.samples] == [pytest.approx(1.5)] * 2  # 0.5 + 1.0 backoff
    assert result.stats.n_retries == 4
