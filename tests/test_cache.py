import sqlite3
import threading

import pytest

from llmeval import run_eval
from llmeval.models import (
    CachedClient,
    Completion,
    DiskCache,
    GenerationParams,
    MockClient,
    ModelClient,
    ServerError,
    cache_key,
)
from llmeval.types import Sample

GREEDY = GenerationParams()


@pytest.fixture
def cache(tmp_path):
    c = DiskCache(tmp_path / "cache.sqlite")
    yield c
    c.close()


# --- keys -------------------------------------------------------------------

def test_key_is_stable_and_hex():
    k1 = cache_key("openai:gpt", "hi", GenerationParams(max_tokens=10, stop=("\n",)))
    k2 = cache_key("openai:gpt", "hi", GenerationParams(stop=("\n",), max_tokens=10))
    assert k1 == k2
    assert len(k1) == 64 and int(k1, 16) >= 0


@pytest.mark.parametrize("change", [
    {"model": "openai:other"},
    {"prompt": "hi "},  # whitespace matters to the model, so it matters to the key
    {"params": GenerationParams(max_tokens=11)},
    {"params": GenerationParams(temperature=0.5, seed=1)},
    {"params": GenerationParams(stop=("\n",))},
    {"params": GenerationParams(seed=2)},
])
def test_key_changes_with_every_input(change):
    base = {"model": "openai:gpt", "prompt": "hi", "params": GenerationParams(max_tokens=10)}
    assert cache_key(**base) != cache_key(**{**base, **change})


def test_key_handles_unicode():
    assert cache_key("m", "Qu'est-ce que c'est? 東京", GREEDY) != cache_key("m", "Qu'est-ce que c'est? 京都", GREEDY)


# --- store ------------------------------------------------------------------

def test_roundtrip_and_persistence_across_instances(tmp_path):
    path = tmp_path / "nested" / "c.sqlite"  # parent dir is created
    c1 = DiskCache(path)
    c1.set("k", "m", Completion(text="Paris", input_tokens=3, output_tokens=1, finish_reason="stop"))
    c1.close()
    c2 = DiskCache(path)
    got = c2.get("k")
    assert got == Completion(text="Paris", input_tokens=3, output_tokens=1, finish_reason="stop")
    assert len(c2) == 1
    c2.clear()
    assert len(c2) == 0 and c2.get("k") is None
    c2.close()


def test_unreadable_row_is_treated_as_miss(cache):
    conn = sqlite3.connect(cache.path)
    conn.execute("INSERT INTO completions (key, model, value) VALUES ('bad', 'm', '{\"nope\": 1}')")
    conn.commit()
    conn.close()
    assert cache.get("bad") is None
    cache.set("bad", "m", Completion(text="fixed"))
    assert cache.get("bad").text == "fixed"


def test_concurrent_writes_from_threads(cache):
    def worker(t):
        for i in range(50):
            cache.set(f"{t}-{i}", "m", Completion(text=str(i)))
            assert cache.get(f"{t}-{i}").text == str(i)

    threads = [threading.Thread(target=worker, args=(t,)) for t in range(8)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert len(cache) == 400


# --- CachedClient ------------------------------------------------------------

def test_second_call_is_a_hit_and_skips_the_model(cache):
    inner = MockClient({"q": "a"})
    client = CachedClient(inner, cache)
    first = client.complete("q")
    second = client.complete("q")
    assert first.text == second.text == "a"
    assert (first.cached, second.cached) == (False, True)
    assert inner.calls == ["q"]
    assert (client.hits, client.misses) == (1, 1)


def test_different_params_are_different_entries(cache):
    inner = MockClient({"q": "a"})
    client = CachedClient(inner, cache)
    client.complete("q", GenerationParams(max_tokens=5))
    client.complete("q", GenerationParams(max_tokens=6))
    assert len(inner.calls) == 2


def test_sampled_requests_bypass_cache_by_default(cache):
    inner = MockClient({"q": "a"})
    client = CachedClient(inner, cache)
    hot = GenerationParams(temperature=0.8)
    client.complete("q", hot)
    client.complete("q", hot)
    assert len(inner.calls) == 2 and len(cache) == 0


def test_seeded_sampling_is_cached(cache):
    inner = MockClient({"q": "a"})
    client = CachedClient(inner, cache)
    seeded = GenerationParams(temperature=0.8, seed=7)
    client.complete("q", seeded)
    client.complete("q", seeded)
    assert len(inner.calls) == 1


def test_cache_sampled_opt_in(cache):
    inner = MockClient({"q": "a"})
    client = CachedClient(inner, cache, cache_sampled=True)
    hot = GenerationParams(temperature=0.8)
    client.complete("q", hot)
    client.complete("q", hot)
    assert len(inner.calls) == 1


def test_failures_are_not_cached(cache):
    class FailOnce(ModelClient):
        name = "failonce"
        calls = 0

        def complete(self, prompt, params=None):
            self.calls += 1
            if self.calls == 1:
                raise ServerError("boom")
            return Completion(text="ok")

    inner = FailOnce()
    client = CachedClient(inner, cache)
    with pytest.raises(ServerError):
        client.complete("q")
    assert len(cache) == 0
    assert client.complete("q").text == "ok"
    assert inner.calls == 2


def test_cache_is_shared_only_by_same_model_name(cache):
    a = CachedClient(MockClient({"q": "from a"}, name="a"), cache)
    b = CachedClient(MockClient({"q": "from b"}, name="b"), cache)
    assert a.complete("q").text == "from a"
    assert b.complete("q").text == "from b"


def test_rerun_through_runner_is_fully_cached(tmp_path):
    samples = [Sample(id=str(i), input=f"q{i}", references=["a"]) for i in range(5)]
    inner = MockClient(default="a")
    client = CachedClient(inner, DiskCache(tmp_path / "c.sqlite"))
    first = run_eval(client, samples)
    second = run_eval(client, samples)
    assert first.n_cached == 0 and second.n_cached == 5
    assert first.aggregates == second.aggregates
    assert len(inner.calls) == 5
