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

## Day 3 (2026-12-16): metric registry, BLEU, ROUGE, embedding similarity

**Built**
- A `Metric` base class. Each metric returns a float in [0, 1] per sample, declares the sample fields it reads (`requires`: references, context), and can override `score_batch` when bulk scoring is cheaper.
- `MetricRegistry`: register by name (directly or as a decorator), create with kwargs (`get_metric("bleu", lowercase=True)`), and discover third-party metrics through the `llmeval.metrics` entry-point group. Plugins load lazily on the first unknown name; a plugin that fails to import is logged and skipped, and a plugin can't shadow a built-in.
- BLEU written from scratch to match sacrebleu's defaults: the mteval-v13a tokenizer, n-gram clipping across references, closest-reference brevity penalty (ties go to the shorter one), "exp" smoothing and effective order for sentence BLEU. `BleuStats` adds up across segments, so `corpus_bleu()` reuses the same code.
- ROUGE-1, ROUGE-2 and ROUGE-L F-measure matching Google's `rouge-score` tokenizer. LCS uses a two-row DP, so memory is O(min(n, m)).
- Embedding similarity behind an `Embedder` protocol: a lazy-loading `SentenceTransformerEmbedder` (new `[embeddings]` extra) and a `HashingEmbedder` (signed feature hashing of character 3 to 5-grams, using blake2b so results are the same in every process). One batched encoder call per run: every distinct string is embedded once.
- Runner rework: metrics are resolved and every sample is checked against every metric's requirements before the first model call, with all problems reported in one error. Scoring happens per metric over the whole batch, errored samples still score 0 and are never passed to metrics, and any score that is NaN, outside [0, 1] or the wrong count raises `MetricError` naming the metric. Old-style `{"name": fn}` metric dicts still work through `FunctionMetric`.
- `scripts/check_metric_agreement.py` compares our BLEU/ROUGE with the reference packages and times both.
- Tests went from 109 to 179. The suite also passes on Python 3.10 locally (CI covers 3.10 to 3.13).

**Learned**
- Exporting the default registry instance as `llmeval.metrics.registry` shadowed the submodule of the same name. `from llmeval.metrics import registry` returned the object, not the module, so `monkeypatch.setattr(registry, "entry_points", ...)` failed in the plugin tests. Renamed the instance to `default_registry`. A package attribute and a submodule should never share a name.
- Effective order matters a lot for short answers. Unsmoothed BLEU of a perfect two-word answer ("New Delhi" vs "New Delhi") is 0, because there are no 3- or 4-grams and log(0) wipes out the geometric mean. With effective order it's 1.0. That's why mean sentence BLEU and corpus BLEU are different numbers, and the README says which one the runner reports.
- My first timing script made our ROUGE look 3 to 5x faster than `rouge-score`. The reference scorer was computing ROUGE-1, ROUGE-2 and ROUGE-L on every call while ours computed one. With one scorer per type, the gap is about 1.5 to 2x. Benchmarks need the same work on both sides.
- `rouge-score` takes `(target, prediction)`, the reverse of ours. F-measure is symmetric in precision and recall, so the agreement test can't catch a swapped argument order on its own. The README examples and docstrings state the order explicitly.
- The first draft of embedding similarity built a full T x T cosine matrix over all distinct texts. For 1000 samples with two references, that's 3000 x 3000 float64 = 72 MB for numbers we mostly throw away. It now only computes prediction vs reference dot products on normalised rows.

**Tools added**
- `numpy` (core dependency): vector math for embeddings now, bootstrap resampling on day 8.
- `sacrebleu` and `rouge-score` (dev only): reference implementations that our BLEU and ROUGE are tested against. Writing the metrics ourselves keeps the runtime dependency list short and lets every scoring rule be read and tested, and the cross-check proves they match the numbers people report in papers.
- `sentence-transformers` (optional `[embeddings]` extra) for real embedding models.
- `importlib.metadata.entry_points` (standard library) for plugin discovery, the same mechanism pytest uses for its plugins.

**Numbers** (`python scripts/check_metric_agreement.py --n 2000 --seed {0,1,2}`, Python 3.13, 2 vCPU Xeon 2.10 GHz; pairs are synthetic random token sequences built to stress the tokenizers)
- Agreement over 6,000 pairs: max |ours - sacrebleu| for sentence BLEU = 1.1e-16 (float rounding); ROUGE-1, ROUGE-2 and ROUGE-L identical to `rouge-score` (difference 0.0). 5,309 of the 6,000 pairs had non-zero BLEU, so the check isn't just comparing zeros. Corpus BLEU on 300 pairs also matches to 1e-9.
- Time per pair, ours vs reference: BLEU 82 to 113 us vs 82 to 117 us (about the same), ROUGE-1 20 to 24 us vs 36 to 44 us, ROUGE-L 24 to 36 us vs 36 to 54 us. This is a shared 2 vCPU machine, so treat these as rough.
- No model or embedding weights were downloaded today (huggingface.co is not reachable from this environment). Sentence-transformers is tested with a fake model; the first real embedding numbers will come with experiment 2.
