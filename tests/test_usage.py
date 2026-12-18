import numpy as np
import pytest
from pydantic import ValidationError

from llmeval.types import SampleResult
from llmeval.usage import LatencySummary, Pricing, compute_stats


def sr(i: int, latency: float, *, wait: float = 0.0, cached: bool = False, error: str | None = None,
       tokens: tuple[int, int] = (10, 5), retries: int = 0) -> SampleResult:
    return SampleResult(sample_id=str(i), input="q", output="a", references=[], scores={},
                        latency_s=latency, wait_s=wait, cached=cached, error=error,
                        input_tokens=tokens[0], output_tokens=tokens[1], retries=retries)


def test_pricing_cost_per_million_tokens():
    p = Pricing(input_per_mtok=0.15, output_per_mtok=0.60)
    assert p.cost(1_000_000, 0) == pytest.approx(0.15)
    assert p.cost(2000, 500) == pytest.approx(0.0003 + 0.0003)
    assert p.cost(0, 0) == 0.0


@pytest.mark.parametrize("kw", [{"input_per_mtok": -1, "output_per_mtok": 1}, {"input_per_mtok": 1}])
def test_pricing_validation(kw):
    with pytest.raises(ValidationError):
        Pricing(**kw)


def test_latency_percentiles_use_linear_interpolation():
    values = list(range(1, 101))
    s = LatencySummary.from_values(values)
    assert s.n == 100 and s.max == 100 and s.mean == pytest.approx(50.5)
    assert s.p50 == pytest.approx(50.5)
    assert s.p95 == pytest.approx(np.percentile(values, 95)) == pytest.approx(95.05)
    assert s.p99 == pytest.approx(99.01)


def test_latency_summary_of_nothing_is_none_and_of_one_value_is_that_value():
    assert LatencySummary.from_values([]) is None
    one = LatencySummary.from_values([0.3])
    assert one.p50 == one.p95 == one.p99 == one.max == 0.3


def test_stats_separate_cached_errored_and_waiting_time():
    samples = [
        sr(0, 1.0),
        sr(1, 3.0, wait=2.0, retries=2),  # model took 1 s, 2 s were backoff
        sr(2, 0.0001, cached=True, tokens=(50, 7)),
        sr(3, 30.0, error="ModelTimeoutError: timed out", tokens=(0, 0)),
    ]
    st = compute_stats(samples, wall_time_s=2.0, concurrency=4, pricing=Pricing(input_per_mtok=1, output_per_mtok=2))
    assert st.n_samples == 4 and st.n_model_calls == 3 and st.n_errors == 1 and st.n_retries == 2
    assert st.service.n == 2 and st.service.max == pytest.approx(1.0)  # 3.0 - 2.0 wait
    assert st.end_to_end.max == pytest.approx(3.0)
    assert st.total_wait_s == pytest.approx(2.0)
    assert st.throughput_per_s == pytest.approx(2.0)
    assert (st.input_tokens, st.output_tokens) == (20, 10)
    assert (st.cached_input_tokens, st.cached_output_tokens) == (50, 7)
    assert st.cost_usd == pytest.approx((20 + 20) / 1e6)
    assert st.cost_usd_uncached == pytest.approx((70 + 34) / 1e6)


def test_stats_for_an_empty_run():
    st = compute_stats([], wall_time_s=0.0, concurrency=1)
    assert st.n_samples == 0 and st.throughput_per_s == 0.0
    assert st.service is None and st.end_to_end is None and st.cost_usd is None


def test_service_latency_is_never_negative():
    # Clock skew between the wait measurement and the outer timer must not produce negative latencies.
    st = compute_stats([sr(0, 0.5, wait=0.5000001)], wall_time_s=1.0, concurrency=1)
    assert st.service.p50 == 0.0
