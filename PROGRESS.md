# Progress log

## Day 1 (2026-12-12): scaffold, data model, first metrics

**Built**
- Project scaffold: `src/` layout, `pyproject.toml`, pytest config, `.gitignore`.
- Pydantic models for the whole pipeline: `Sample` -> `Prediction` -> `SampleResult` -> `RunResult`.
- JSONL and CSV loaders. They accept common field aliases (`question`/`prompt` for input, `answer`/`answers` for references), parse JSON lists inside CSV cells, and reject duplicate IDs.
- Exact match and token F1, using the SQuAD normalization (lowercase, strip punctuation and articles, collapse whitespace), with best-over-references scoring.
- `ModelClient` interface, plus `MockClient` (canned answers for tests) and `EchoClient` (a dumb baseline).
- `run_eval()`: formats the prompt template, calls the model, times each call, scores the output and averages per metric.
- 17 tests, all passing in about 0.2 s.

**Learned**
- Token F1 has to use a multiset intersection (`Counter & Counter`), not a set. With sets, "paris paris" vs "paris" gets full overlap. The correct F1 is 0.67, and there's a test pinning it.
- Normalization can turn a non-empty answer into an empty string ("the" becomes nothing). You have to decide explicitly what that scores. Here, empty vs empty is 1 and empty vs non-empty is 0, matching the SQuAD script.
- Errored samples should score 0, not be skipped. Dropping them makes a flaky model look more accurate than it is.

**Tools added**
- `pydantic` for typed, validated data models that also serialize to JSON for free (useful for saving runs later).
- `pytest` for tests. `tmp_path` fixtures keep the dataset tests self-contained.

**Numbers**
- On the bundled 8-question capitals set, `EchoClient` (repeat the prompt back) scores EM 0.0 and F1 0.0. This confirms the metrics don't reward a model that just echoes the question.

## Day 2 (2026-12-15): real model clients, retries, response cache, CI

**Built**
- `GenerationParams` (frozen pydantic model: temperature, max_tokens, top_p, stop, seed) passed through the runner to every client. Frozen so it can be hashed into a cache key.
- An error taxonomy in `models/errors.py`. `RetryableError` covers 429, 408, 5xx (including Anthropic's 529 "overloaded"), timeouts and dropped connections. Bad keys, bad requests and unparseable bodies are fatal. `parse_retry_after` reads `retry-after-ms`, plain seconds, and HTTP dates.
- `RetryingClient` with capped exponential backoff and full jitter. It never retries sooner than the server's Retry-After, and fails immediately if the server asks for more than 60 s (a daily quota is not worth waiting out mid-run).
- `DiskCache` on SQLite (WAL mode, thread-safe) and `CachedClient`. Keys are SHA-256 of canonical JSON over (cache version, model, prompt, params).
- `OpenAIClient` (also works with vLLM, Ollama, llama.cpp via `base_url`), `AnthropicClient`, and a local `HuggingFaceClient` that uses the tokenizer's chat template and greedy decoding at temperature 0. All three use raw `httpx` or `transformers`, no vendor SDKs.
- `make_client("openai:gpt-4o-mini", cache_path=...)` builds `Cached(Retrying(backend))`.
- Runner now records tokens and cache hits per sample, and the generation params per run.
- ruff config and a GitHub Actions workflow: lint plus pytest on Python 3.10, 3.11, 3.12 and 3.13.
- Tests went from 17 to 109, all offline. API clients are tested against `httpx.MockTransport`: request bodies and headers, every status-code mapping, timeouts, connection resets, malformed 200 responses, and a 429 then 502 then 200 sequence through the retry wrapper.

**Learned**
- Ordering the wrappers matters. Cache has to sit outside retry: a hit should skip the retry loop entirely, and a failed call must never be written to the cache. There's a test for each.
- Caching sampled output is a trap. If you cache a temperature 0.8 call, every rerun returns the same "random" answer and you lose the variance you might be trying to measure. Only greedy or seeded calls are cached by default. That exposed a second trap: the Anthropic API has no seed parameter, so silently dropping it would make the cache treat random output as reproducible. The client now raises instead.
- My first HF client test failed on an off-by-one I wrote into the test itself: the chat-templated prompt has 3 whitespace tokens, not 2. The fake tokenizer did exactly what it should; the expectation was wrong.
- SQLite WAL files grow until a checkpoint. With one commit per row, 1000 entries left a ~4 MB `-wal` file next to a ~230 KiB database. It's bounded (the default checkpoint is 1000 pages), but my first benchmark only measured the main file and reported 4 KiB, which was wrong. The script now counts both files.

**Tools added**
- `httpx`: HTTP client with fine-grained timeouts and `MockTransport`, which lets the tests fake an API server in-process. Chosen over the vendor SDKs to keep one dependency and keep retry behavior under our control.
- `sqlite3` (standard library) for the cache: one file, concurrent readers, no server.
- `ruff` for lint and import sorting, `GitHub Actions` for CI.
- Optional `transformers` + `torch` extra for local models.

**Numbers** (from `python scripts/bench_cache.py`, MockClient, Python 3.13, 2 vCPU Xeon 2.10 GHz)
- 1000 samples, 3 runs: cold run 0.22 to 0.30 ms per sample including the cache write; fully cached rerun 0.047 to 0.054 ms per sample.
- With a simulated 50 ms model call, 200 samples took 10.27 s cold and 0.015 s from cache.
- No real API or local model calls were made today (no keys or model weights in this environment). The first real model numbers come with the experiments.
