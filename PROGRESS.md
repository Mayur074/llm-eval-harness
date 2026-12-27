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

## Day 4 (2026-12-17): YAML run configs, CLI, run manifests, lock file

**Built**
- `RunConfig` (pydantic, `extra="forbid"` everywhere): model spec and kwargs, cache, retry policy (`null` turns it off), dataset path with `limit` and seeded `shuffle`, metrics as names or `{name, as, params}`, prompt `template` or `template_file`, generation params, seed, output dir. A typo like `params.temprature` fails with its full location instead of being ignored.
- Templates are checked at load time with `string.Formatter().parse`: unknown fields (`{question}`), unbalanced braces, and templates that never use `{input}` (every sample would get the same prompt) are rejected before anything runs.
- Configs refuse credentials: any `model.kwargs` key containing `api_key`, `token`, `secret` or `password` is an error that points to the environment variable instead. Configs are meant to be committed.
- `--set key.path=value` overrides, including list items (`metrics.1.params.embedder=hashing` expands the `"embedding_similarity"` shorthand into a mapping on the fly).
- `RunManifest` per run: git commit, branch and dirty flag (tracked files only), config hash, dataset sha256, a hash of the sample ids actually used, seed and which RNGs were seeded, Python and package versions, start/end time, the exact command.
- `run_from_config()` and `plan_run()` (dry run: loads data, builds metrics, checks requirements, renders the first prompt, never builds the model client).
- Run store: `runs/<name>-<UTC time>-<hash8>/` with `config.yaml`, `manifest.json`, `summary.json`, `samples.jsonl`. Written to a hidden temp directory and renamed at the end, so a crash leaves nothing half-written. `load_run` checks every file is there and that the sample count matches the manifest.
- `compare_runs()`: means recomputed over shared sample ids only, per-sample wins/losses/ties, and warnings when runs aren't like-for-like (dataset content, config beyond the model, different or dirty commits, metrics in only one run).
- CLI with argparse: `llmeval run [--dry-run] [--set ...]`, `llmeval compare A B [--json]`, `llmeval metrics`. Exit code 2 for problems you fix in the config or data (including a missing API key), 1 for run failures.
- A `mock:` provider in `make_client` so a config can run fully offline (`configs/capitals_mock.yaml`), plus example configs for OpenAI and local Qwen2.5-0.5B.
- `requirements.lock` with hashes, and a new CI job that installs from it and runs the suite plus a CLI smoke run.
- Tests went from 179 to 290.

**Learned**
- YAML-typed overrides need a guard. `--set "template=Q: {question}"` was parsed by PyYAML as the mapping `{"Q": {"question": None}}`, so the test expecting "unknown field" got a type error instead. Overrides are now YAML-parsed only when the result is a scalar, or when the text explicitly starts with `[` or `{`. Related: PyYAML follows YAML 1.1, so `--set x=012` gives the integer 10 (octal). That matches what the same value would do inside the config file, so it's pinned in a test rather than special-cased.
- A pydantic `model_validator(mode="after")` that compared `template` and `template_file` fired again when the loaded config was nested inside `RunRecord`, because by then `template` holds the file's text by design. Moving the check to a `mode="before"` validator that only looks at raw dict input fixed it: the rule is about what the user wrote, not about the loaded object.
- What goes into the config hash is a design decision, not a detail. It includes everything that can change a score and excludes the run name, description and output/cache locations. The dataset path is excluded too and the dataset's sha256 goes in the manifest instead: moving a file shouldn't make two runs look different, and editing one in place should.
- `seed` and `params.seed` are kept separate on purpose. Folding the run seed into the provider's sampling seed would silently flip sampled calls to "cacheable" (seeded counts as deterministic in the cache) and would break Anthropic runs, which reject `seed`.
- Seeding torch inside `seed_everything` would mean importing it, which costs seconds on every run that doesn't need it. It's seeded only if already in `sys.modules`, and seeding happens after the client is built so the HF client's torch import is covered.

**Tools added**
- `PyYAML` (core dependency, `safe_load` only) for run configs. Chosen over TOML because nested lists of metric mappings read better in YAML, and over Hydra/OmegaConf because pydantic already does the validation and a 40-line override function covers what's needed.
- `argparse` (standard library) for the CLI. Three commands didn't justify adding click or typer.
- `uv pip compile --universal --generate-hashes` for the lock: one file that resolves for Python 3.10 to 3.13 (numpy gets per-version markers), and `pip install --require-hashes` refuses anything that doesn't match.

**Numbers** (2 vCPU Xeon 2.30 GHz, Python 3.13)
- Offline mock run (`configs/capitals_mock.yaml`, 8 samples, 4 metrics): exact match 0.375, F1 0.375, ROUGE-L 0.375, hashing-embedding similarity 0.3874. The mock model knows 4 capitals but gets Australia wrong (Sydney), so 3 of 8 is the expected answer, and the test pins it.
- `llmeval run` on that config takes 0.21 to 0.27 s wall clock (median 0.23 s, 7 runs), almost all of it imports (`python -X importtime`: about 0.15 s for `llmeval.cli`, numpy and pydantic the largest parts).
- The locked install passes all 290 tests on Python 3.10 and 3.11 in fresh virtualenvs; the dev install passes on 3.13.
- No real model was called today (no API keys or model weights in this environment).

## Day 5 (2026-12-18): concurrency, rate limiting, latency and cost tracking, run index

**Built**
- Concurrent generation in the runner: `run_eval(..., concurrency=16)` uses a thread pool, returns predictions in sample order whatever order they finish in, and reports progress. On Ctrl-C (or an exception from the progress callback) calls that haven't started are cancelled and calls in flight finish, so no worker thread is left running. `arun_eval` runs the whole evaluation in a worker thread for async callers (the multi-agent project will need this).
- `ModelClient.max_concurrency`: a backend can cap how many calls it takes. The Hugging Face client sets 1, and every wrapper passes the cap through.
- `models/ratelimit.py`: token buckets for requests per minute and tokens per minute behind one lock. A request that can't go now reserves its share (the bucket goes negative) and sleeps until the refill covers it. TPM is estimated as prompt chars / 4 + max_tokens, then corrected from reported usage. `RateLimitedClient` sits inside retry and cache: `Cached(Retrying(RateLimited(backend)))`.
- `Completion`, `Prediction` and `SampleResult` now carry `wait_s` (time in the limiter and retry backoff) and `retries`. Failed calls carry them too, on the exception.
- `usage.py`: `RunStats` on every `RunResult` with wall time, throughput, retries, wait time, latency percentiles in two views (`service` = model time without our waits, `end_to_end` = what the caller saw), tokens spent and tokens served from cache, and cost from a `Pricing` you pass in (no built-in price table on purpose).
- Config: top-level `concurrency`, `model.rate_limit`, `model.pricing`. All three are left out of the config hash, so the capitals mock config still hashes to `c86085ccb5b2`, the same as yesterday (checked against the day-4 commit).
- `index.py`: a SQLite index of saved runs (`runs/index.sqlite`), filled by `save_run` and rebuildable from the run directories. Aggregates are a JSON column, so `json_extract(aggregates, '$.f1')` works for any metric. New `llmeval runs [DIR] --model --name --limit --rebuild --json` command, and `llmeval run` now prints latency, tokens and cost.
- `scripts/bench_concurrency.py`: concurrency sweep against a simulated model, and "retries only" vs "client-side limiter" against a simulated rate-limited server.
- Tests went from 290 to 367. Passes on Python 3.10 and 3.13 locally.

**Learned**
- Retries alone are not a rate-limit strategy. Against a simulated server allowing 20 requests/s, 32 concurrent workers with the default retry policy (4 attempts) lost 55 to 63 of 200 samples to repeated 429s across three seeds. That run also *looked* faster (7.7 to 8.3 s vs 10.3 to 10.5 s) because the failed samples finished early. In an eval those samples score 0, so the metrics would silently be wrong. With the client limiter set to 95% of the server's limit, there were 0 429s and 0 failures.
- The same benchmark exposed a bug in my own stats: the run reported 199 retries while the server had sent 423 429s. Retries were recorded on the returned `Completion`, so samples that failed after all retries reported none. The retry wrapper now attaches `retries` and `wait_s` to the exception it re-raises, and the counts reconcile: 429s = retries + failed samples (442 = 382 + 60 for seed 0).
- Two runs of one config in the same second share a run id. `save_run` already gave the second directory a `-2` suffix, but the manifest inside still had the old id, so the new index (keyed on run id) silently kept one row for two runs. Found it by running the CLI twice in a loop. The saved manifest's `run_id` now always equals the directory name. My first fix mutated the caller's record, which broke an existing test that saves one record three times (`-2`, then `-2-2`); it now saves a copy.
- A token bucket that polls ("sleep a bit, check again") lets a late thread jump ahead of one that has waited longer, and deadlocks on any request bigger than the bucket. Reserving first and sleeping for the computed deficit fixes both: requests are served in arrival order and a 2,000-token prompt under a 1,000-token bucket waits a finite time.
- Latency has to exclude our own waiting. With rate limiting on, end-to-end p95 was about 1.7 s while the model's own p95 was around 110 ms; a single "latency" number would have blamed the model for our throttling.

**Tools added**
- `concurrent.futures.ThreadPoolExecutor` and `asyncio.to_thread` (standard library). Chose threads over an async rewrite: all backends are blocking, network waits release the GIL, and threads work in Jupyter and inside other event loops without `asyncio.run` errors. No new dependencies today.
- SQLite again (standard library), this time as a derived index with `PRAGMA user_version` for schema versioning: an unknown version is dropped and rebuilt instead of migrated, because the run directories are the source of truth.

**Numbers** (`python scripts/bench_concurrency.py --n 200 --seed {0,1,2}`; simulated model with log-normal latency, median 50 ms, sigma 0.5; Python 3.13, 2 vCPU x86_64. These are harness numbers, not provider latency.)
- Wall time for 200 samples: concurrency 1: 11.25 to 11.56 s; 4: 2.86 to 3.00 s; 16: 0.75 to 0.87 s; 64: 0.25 to 0.33 s (speedup 34.9 to 45.3x).
- Model latency stayed flat across concurrency levels (seed 0: p50 52.5 to 52.7 ms, p95 112.8 to 112.9 ms from 1 to 64 workers), so the thread pool adds no measurable per-call overhead at this scale.
- Rate-limit comparison (server limit 20 req/s, concurrency 32): retries only: 438 to 446 429s, 55 to 63 failed samples, end-to-end p95 2.5 to 2.7 s. Client limiter + retries: 0 429s, 0 failures, 19.1 to 19.4 samples/s (limiter set to 19/s), end-to-end p95 1.73 to 1.75 s.
- No real model or API was called today (no keys or weights in this environment).

## Day 6 (2026-12-19): LLM-as-judge

**Built**
- `llmeval.judges`, a new package:
  - `Rubric` (pydantic, frozen): a criterion plus an anchor description for every level of the scale, validated so a 1 to 5 rubric can't skip a level. Built-in `correctness` (reads the reference), `helpfulness`, `faithfulness` (reads the context). Rubrics can also be written inline in a YAML config.
  - Prompt templates for pointwise, pairwise and repair. The reply schema puts `reasoning` before the score so the model writes its justification before it commits to a number. Sample text sits in tagged blocks marked as data.
  - `extract_json` + `parse_reply`: finds the JSON object in a reply (whole text, ```json fences, or the first balanced `{...}` span, with a string-aware scanner so braces inside strings don't count), then validates it against a pydantic schema. Error messages are written so they can be sent straight back to the judge.
  - `JudgeCaller`: ask, parse, run a semantic check (score inside the scale), and on failure send one repair prompt that quotes the bad reply and says what was wrong. A second failure is a `JudgeError`.
  - `PointwiseJudge`, a regular `Metric` registered as `judge`. Its `requires` comes from the rubric, so a correctness judge on a dataset without references is rejected before any call. Judge calls run concurrently (respecting the judge client's `max_concurrency`). `on_error="raise"` (default) fails with the sample ids; `"zero"` scores failures 0 and records why.
  - `PairwiseJudge` with `order="both" | "random" | "fixed"`. "both" judges each pair in both orders and calls an inconsistent pair a tie. `summarize` gives wins, ties, win rate (ties as half), consistency, and first-position rate. `pair_runs` lines two saved runs up on shared sample ids and refuses runs whose inputs differ.
  - `cohen_kappa` (unweighted, linear, quadratic) and `percent_agreement`, for experiment 1's judge vs human agreement.
- `Metric.score_batch_with_details`: any metric can now return an explanation per item. The runner saves them as `SampleResult.details`, so judge scores, rationales and repair counts land in `samples.jsonl` (the day 10 HTML report will show them).
- Config changes: metric `params` now get the same "no credentials in config files" check as `model.kwargs`; a judge's `cache`, `concurrency` and `rate_limit` are left out of the config hash (same rule as for the model). Bad metric params, such as an unknown rubric, are now a config error (exit code 2) instead of a traceback. The capitals mock config still hashes to `c86085ccb5b2`.
- `configs/capitals_judge_mock.yaml` (offline judge demo, also run in CI) and `scripts/simulate_position_bias.py`.
- Tests went from 367 to 444.

**Learned**
- My "lossless" JSON repair wasn't. The first version removed trailing commas with a regex, `,(\s*[}\]])`, and the test `{"r": "a, }", "s": 1,}` came back as `{"r": "a }"}`: the regex also ate a comma inside the reasoning string. It's now a small scanner that tracks whether it's inside a string. The curly-quote fix can't be made fully lossless (a curly quote inside the reasoning becomes a straight one), so it's only tried after strict parsing and the comma fix have both failed.
- Pydantic's lax mode turns `{"score": true}` into `score=1`. A judge answering `true` is broken, not saying "1 out of 5", so booleans are rejected before coercion. `"4"` and `4.0` are still accepted; `3.5` goes back to the judge.
- Order swapping doesn't remove a position bias, it turns it into ties. In the simulation a judge that picks the first answer 30% of the time rated a clearly better answer at a 0.84 to 0.86 win rate instead of 1.0. Swapping guarantees the bias can't hand a win to the worse answer, but the measured gap shrinks, so the consistency rate has to be reported next to every pairwise win rate.
- `sklearn` returns NaN for kappa when both raters use a single label, and so does ours. Returning 1.0 ("perfect agreement") would be wrong: kappa is chance-corrected, and if chance agreement is already 100% there is nothing left to measure.

**Tools added**
- No new runtime dependencies. Judges reuse `ModelClient` and the existing cache, retry and rate-limit wrappers, which is the main reason a judge is just another client and not a separate integration.
- `scikit-learn` was installed temporarily (not added to the project) to cross-check `cohen_kappa`.

**Numbers** (Python 3.13, 2 vCPU Xeon 2.10 GHz)
- `cohen_kappa` vs `sklearn.metrics.cohen_kappa_score` on 3,000 random rater pairs (2 to 6 labels, 2 to 79 items) x 3 weightings: 8,976 defined comparisons, max absolute difference 4.4e-16.
- Position-bias simulation (`python scripts/simulate_position_bias.py --n 500 --seeds 0 1 2`, 500 pairs, 1,000 judge calls per row, simulated judge, not a real model). Ranges over three seeds, expected value in brackets:
  - bias 0.0: consistency 1.000 [1.000], first-position rate 0.500 [0.500], better-answer win rate 1.000 [1.000]
  - bias 0.1: 0.878 to 0.908 [0.900], 0.546 to 0.561 [0.550], 0.939 to 0.954 [0.950]
  - bias 0.3: 0.680 to 0.722 [0.700], 0.639 to 0.660 [0.650], 0.840 to 0.861 [0.850]
  - bias 0.5: 0.478 to 0.512 [0.500], 0.744 to 0.761 [0.750], 0.739 to 0.756 [0.750]
  The largest miss (0.878 vs 0.900) is about 1.6 standard errors for n = 500, so the statistics recover the planted bias. The full script runs in under a second.
- No real judge model was called today (no API keys or model weights reachable from this environment). Experiment 1 will need a real judge: either an API key or Qwen2.5-1.5B-Instruct in Colab.

**Schedule note**: the roadmap's day 6 landed on calendar day 8, so days 7 to 14 have to fit 2026-12-20 to 2026-12-27, one milestone per day.

## Day 7 (2026-12-20): RAG evaluation, plus a first measurement on real human labels

**Built**
- `llmeval.rag`, a new package with four metrics, all registered by name so YAML configs can use them:
  - `faithfulness`: split the answer into claims, check each against the retrieved context, score the supported share.
  - `context_recall`: the same computation on the reference answer (did retrieval find what the answer needed?).
  - `context_precision`: average precision of the useful chunks, in retrieval order ([useful, not] = 1.0, [not, useful] = 0.5).
  - `answer_relevance`: the judge writes questions the answer would reply to; score is their mean cosine similarity to the real question, 0 if the judge calls the answer noncommittal.
- Each metric is assembled from parts, and every LLM part has an offline twin: `LLMClaimExtractor` / `SentenceClaimExtractor`, `LLMClaimVerifier` / `LexicalClaimVerifier`, `LLMChunkRelevance` / `LexicalChunkRelevance`. The offline versions make the metrics runnable in CI with no model and give experiment 2 a free baseline.
- The LLM verifier labels each claim supported / contradicted / not_found and must quote its evidence. The quote is checked against the context (case, punctuation and spacing ignored, `...` splits it into fragments that must appear in order, whole words only). Unfound quotes are counted as `n_unverified_support`, or downgraded to not_found with `unquoted_support: reject`.
- Claims are verified 10 per judge call. Replies must number their verdicts exactly 1..n; anything else gets the repair prompt from day 6. Per-sample details list every claim with verdict, reasoning and evidence, plus `judge_usage` (calls, repairs, tokens).
- The lexical verifier: content-word coverage against single sentences and adjacent sentence pairs within a chunk, plus two hard rules: every number in the claim must be in the passage, and claim and passage must agree on negation.
- `data/samples/rag_mini.jsonl` (8 hand-written samples, synthetic answers, one failure mode each) and `configs/rag_mock.yaml`, which now runs in CI. `configs/rag_openai.yaml` for a real judge.
- `scripts/ragtruth_lexical_baseline.py` and `experiments/ragtruth_lexical_baseline/`: the offline faithfulness check against human hallucination labels on RAGTruth.
- Tests went from 444 to 503 (59 new). RAG tests also pass on Python 3.10.

**Learned**
- My sentence splitter treated "No." as the abbreviation for "number", so the reference "No. The Great Wall is not visible..." stayed one sentence and the negation check then failed on the word "no". "No.", "Fig." and "p." now only count as abbreviations when a digit follows.
- A negation check has to go both ways. The first version only required a negated claim to match a negated passage, so "Yes, the Great Wall is visible from the Moon" was supported by "The wall is not visible from the Moon" (88% word coverage). Claim and passage now have to agree on polarity. This rejects a few true matches, which is the right side to err on for a faithfulness check.
- The lexical verifier still has a false positive I left in the fixture on purpose: "They also store the cell's genetic material" is "supported" by "The nucleus contains most of the cell's genetic material" (75% coverage, pronoun subject dropped as a stopword). Word overlap can't see who the sentence is about.
- On real data, the free baseline catches 77% of human-labelled hallucinated sentences but only 14% of what it flags is a real hallucination. The surprise: answer length alone separates hallucinated from clean answers better (AUROC 0.729 vs 0.681). Without that trivial baseline I would have reported 0.68 as a decent result. Mean faithfulness per model still ranks the six models in exactly the human order, and not in length order, so it is a system-ranking tool, not a per-answer detector.
- The best coverage threshold on the train split was 0.4, far below the 0.75 default I picked by hand on toy sentences. I chose the threshold on train and reported test once; the improvements suggested by reading test errors (ignore "(Passage 2)" citation markers, drop framing sentences) are written down as next steps to be tuned on train, not applied to the test number.

**Tools added**
- No new dependencies. RAG judges reuse `JudgeCaller` (parsing, repair), `ModelClient` wrappers (cache, retry, rate limit) and the embedder from day 3.
- RAGTruth (Niu et al., ACL 2024, MIT licence) as the first real human-labelled dataset, downloaded from GitHub with sha256-pinned files into a git-ignored `data/external/`.

**Numbers**
- Offline RAG config (`llmeval run configs/rag_mock.yaml`, 8 synthetic samples): faithfulness 0.4375, context recall 0.9375, context precision 0.8125, token F1 0.6334. Pinned in a test. The flipped-negation sample scores F1 0.78 and faithfulness 0.
- RAGTruth QA (`python scripts/ragtruth_lexical_baseline.py --download`), threshold 0.4 chosen on 5,034 train answers, reported on 900 test answers / 5,681 sentences (364 human-labelled hallucinated), 95% bootstrap CIs over answers (1,000 resamples, seed 0):
  - sentence precision 0.140 [0.113, 0.168], recall 0.766 [0.701, 0.823], F1 0.237 [0.197, 0.277]
  - answer AUROC 0.681 [0.646, 0.716]; answer length alone 0.729 [0.684, 0.773]
  - mean faithfulness per model, GPT-4 0.888, GPT-3.5 0.709, Mistral-7B 0.640, Llama-2-70B 0.592, Llama-2-13B 0.514, Llama-2-7B 0.450, same order as the human hallucination rates (0.007 to 0.347)
  - 110 s on 2 vCPUs, Python 3.13.
- In a sample of 25 false positives: 7 framing sentences, 3 citation-marker number mismatches, 15 paraphrase or synthesis.
- No LLM judge was called today (no API keys or model weights reachable from this environment). The bootstrap here is inline in the script; it moves to `llmeval.stats` tomorrow.

## Day 8 (2026-12-21): statistics

**Built**
- `llmeval.stats`, a new package that needs only numpy:
  - `bootstrap_ci`: CI for a mean, vectorized (resamples drawn in chunks of about 1M indices), BCa by default with percentile as an option. With `clusters=` it resamples whole groups and the estimate is the ratio of sums, for rows that aren't independent.
  - `bootstrap_stat`: CI for any statistic. It receives resampled unit indices, so AUROC or sentence-level precision over resampled answers works the same way. Undefined resamples (AUROC with one class) are counted in `n_invalid` and skipped.
  - BCa is done by hand: bias correction z0 with ties counted half (matters for 0/1 scores, where many resamples equal the estimate), acceleration from the jackknife (computed in closed form for the mean). When BCa is undefined it falls back to percentile and `Interval.method` says so.
  - `wilson_ci` for proportions. `metric_intervals(run)` picks Wilson for metrics whose scores are all 0/1 and the bootstrap otherwise.
  - `paired_permutation_test`: sign-flip test on per-sample differences, exact enumeration up to 16 non-zero differences (hard cap 20), Monte Carlo with the (count + 1) / (B + 1) estimate above. `paired_bootstrap_ci`, `holm_adjust`.
  - `minimum_detectable_effect`, `required_sample_size`, `ci_halfwidth`, `mde_table` (normal approximation for paired designs).
  - `diebold_mariano` with the Harvey-Leybourne-Newbold correction and a Bartlett-weight fallback when the truncated long-run variance goes negative. Not needed for eval, but the grid forecasting project (project 4) will import it rather than copy it.
  - Student's t without scipy: regularized incomplete beta by continued fraction (modified Lentz).
- `compare_runs` now gives each metric a paired bootstrap CI on the delta, a permutation p-value and a Holm-adjusted p-value; `MetricDelta.significant` uses the adjusted one. `llmeval compare` gained `--confidence`, `--n-resamples`, `--seed`, and prints a note under 30 paired samples.
- `llmeval run` prints a 95% CI next to every aggregate.
- New `llmeval power RUN_A [RUN_B] --sizes ...`: MDE and CI half-width per metric from the per-sample differences of two pilot runs (or CI half-width alone from one run).
- `scripts/ragtruth_lexical_baseline.py` now uses `bootstrap_stat` instead of its own loop.
- `scripts/check_stats_calibration.py` and `experiments/stats_calibration/`: coverage, test size and power checked by simulation.
- scipy added to the dev extra only, for reference checks in tests; lock regenerated (only scipy and nothing else changed).
- Tests went from 503 to 575. The locked install passes all 575 on Python 3.12 in a fresh venv.

**Learned**
- A bootstrap can't fix a sample with no variation. The calibration check found 65.6% coverage for a "95%" CI at n = 10 and 90% accuracy, for BCa, percentile and the normal interval alike. The cause is simple once seen: 0.9^10 = 35% of such evals get everything right, every resample is identical, and the interval collapses to [1, 1]. The Wilson interval gave 93.7% on the same simulated evals, so 0/1 metrics now get Wilson automatically.
- The normal-approximation MDE overpromises. Setting the true difference equal to the reported MDE, the permutation test found it 65.9%, 73.5% and 78.0% of the time at n = 30, 100 and 500, not 80%. Same root cause as the test's conservativeness (false positive rate 1.1% to 3.5% instead of 5%): with 0/1 scores only discordant pairs count, and few of them give a coarse p-value. Experiment 3 will estimate power by resampling real differences instead of trusting the formula.
- On the 8-sample demo, `compare` showed a bootstrap CI of [+0.125, +0.75] (excludes 0) next to an exact p of 0.25 (3 of 3 discordant pairs: 2/2³). Both are computed correctly; the percentile bootstrap undercovers at tiny n because the chance that a resample draws none of the three 1s is (5/8)^8 = 2.3%, under the 2.5% tail. The small-sample note now says to go by the p-value.
- Two bugs found by tests: `required_sample_size` returned 21 for an n that is exactly 20, because the squared formula gives 20.000000000000004 and `ceil` rounds it up (fixed with a 1e-9 tolerance). And a degenerate bootstrap (all resamples equal) was labelled "bca" although no correction was applied; it now says "percentile".
- Making both bootstrap entry points draw from the same random stream paid off: the vectorized mean and the generic per-statistic path give identical intervals for the same seed (a test checks it), and the refactored RAGTruth script reproduced the day 7 CIs exactly. One bound differed in the 17th digit (0.19698385370939422 vs ...425), from `np.quantile` vs `np.nanpercentile` rounding, so the committed results file was left as is.
- For 0/1 scores the sign-flip test *is* the exact McNemar test, and Diebold-Mariano with horizon 1 *is* the paired t-test. Both are now tests against scipy (`binomtest`, `ttest_rel`), and both matched to 1e-8 or better (McNemar to 1e-12). Equivalences like these make better tests than hand-computed examples.

**Tools added**
- No new runtime dependencies. `statistics.NormalDist` (standard library) for the normal quantiles; the t distribution is implemented in under 100 lines rather than pulling scipy (about 40 MB) into every install of the harness.
- `scipy` in the dev extra, used only as a reference implementation in tests (t distribution, incomplete beta, BCa, Wilson, binomial test, paired t-test).

**Numbers** (simulation, no model involved; `python scripts/check_stats_calibration.py --trials 2000`, 75 s on 2 vCPUs, Intel Xeon 2.10 GHz, Python 3.13.18)
- 95% CI coverage over 2,000 simulated evals per cell (Monte Carlo SE 0.005): at n = 100 and 500, BCa covered 0.939 to 0.963 across accuracy at 50% and 90%, F1-like scores and a skewed 1 to 5 judge score. At n = 10: judge score BCa 0.883, percentile 0.864, normal 0.861; F1-like BCa 0.960, percentile 0.922; accuracy at 90%: 0.656 for all three, Wilson 0.937.
- Permutation test false positive rate at alpha 0.05 under the null: 0.011 (n = 20), 0.030 (n = 50), 0.035 (n = 200).
- Power at the reported MDE (30% discordance): n = 30, MDE 0.249, power 0.659; n = 100, 0.148, 0.735; n = 500, 0.068, 0.780.
- Reference checks: t tail probabilities within 1e-9 relative of scipy over 7 df values x 11 t values; exact sign-flip p-values equal scipy's exact binomial test on 40 random 0/1 pairs.
- RAGTruth baseline rerun with the new code: same CIs as day 7 (AUROC 0.681 [0.646, 0.716], sentence F1 0.237 [0.197, 0.277]); 136 s this time against 110 s on day 7, because the generic path recomputes precision, recall and F1 on separate passes over the same draws.
- No real model was called today (no API keys or model weights reachable from this environment).

## Day 9 (2026-12-22): regression gates

**Built**
- `llmeval.gate`:
  - `GatePolicy` (pydantic, strict: an unknown key such as `tolerance:` is an error, not ignored), loaded from YAML with `load_policy`. Per metric: a rule, a `margin` (allowed drop in metric units) and an optional `min_value` floor. Run-level settings: `require_same_dataset`, `require_all_samples`, `max_new_errors`.
  - Two rules. `no_significant_drop` fails when the data show a drop beyond the margin (one-sided paired sign-flip test, Holm-adjusted across the metrics using it). `non_inferior` passes only when the data show the drop is smaller than the margin (one-sided sign-flip test against -margin). The second needs no multiplicity correction: every metric must pass, so it is an intersection-union test and the overall false-pass rate stays at alpha. A `non_inferior` margin of 0 is rejected, since no finite sample can rule out a drop of exactly zero.
  - Run-level failures before any statistics: dataset sha256 changed, baseline samples missing from the candidate, more failed samples than allowed, a gated metric missing from either run, fewer than 2 shared samples.
  - A power column on every check: for `no_significant_drop`, the drop the suite would detect with 80% power at this n; for `non_inferior`, the margin an unchanged system passes with 80% power. Warnings when a drop beyond the margin slipped through for lack of power, or when the margin is tighter than the data can support.
  - `gate_scores` (plain arrays in, checks out) so the multi-agent and fine-tuning projects can gate without saved runs; `gate_runs` for saved runs. Text and GitHub-markdown output.
- `llmeval gate BASELINE CANDIDATE --policy P [--json] [--summary-file F]`. New exit code 3 for "gate failed", separate from 1 (crashed) and 2 (bad config/policy).
- `sim:arithmetic`, a new offline provider: `ArithmeticClient` solves "What is a + b?" and gets a chosen share wrong, picked by a hash of (seed, prompt). Raising `error_rate` only adds errors, so a regression of exactly 7 answers is reproducible in CI.
- `data/samples/arithmetic_200.jsonl` (synthetic, from `scripts/make_arithmetic_dataset.py`), `configs/arithmetic_sim.yaml` (exact match plus character n-gram similarity), `gates/arithmetic.yaml`, and a committed baseline run in `baselines/arithmetic_sim/`.
- CI: a new `eval-gate` job reruns the suite from the locked install, gates it against the baseline, writes the table to the job summary, then plants a regression (`error_rate` 0.10 to 0.15) and requires exit code 3.
- `scripts/simulate_gate.py` and `experiments/gate_operating_characteristics/`: false-fail, detection and false-pass rates of both rules at n = 50, 200, 1000.
- Tests went from 575 to 614. The locked install passes all 614 on Python 3.12 in a fresh venv, and the two CI gate steps behave as expected locally (exit 0, then exit 3).

**Learned**
- The 8-sample capitals config is useless as a gate. Even if 4 of 8 answers go from right to wrong, the exact one-sided p is 1/16 = 0.0625. That is why the CI suite is a new 200-sample set, and why every gate result now prints the smallest drop it could have caught.
- My first `non_inferior` was wrong, and the simulation caught it. It passed when the one-sided 95% bootstrap lower bound cleared -margin. At n = 50 with 10% discordance, a candidate that really was 3 points worse (drop equal to the margin) passed 11.3% of the time instead of at most 5%. With about 5 discordant pairs the bootstrap distribution is lumpy and too narrow, the same small-n undercoverage day 8 found. Switching to the sign-flip test on (d + margin) gave 0.054, 0.051 and 0.043 at n = 50, 200 and 1000, and lost no power at n = 200 and 1000. The 90% bootstrap CI is still shown, but no longer decides anything.
- Which test needs a multiplicity correction depends on what failing means. "Fail if any metric dropped" is a union of tests, so testing two metrics at 0.05 each inflates false fails and Holm is needed. "Pass only if every metric is shown non-inferior" is an intersection-union test and is already at level alpha with no correction; adding Holm there would only cost power.
- Non-inferiority is expensive. With a 3-point margin, an unchanged system passed 14% of the time at n = 50, 39% at n = 200 and 90% at n = 1000. So the shipped CI policy uses it only for the graded metric with a 5-point margin, and the gate says when a margin is too tight.
- A first version of the test helper compared every one of 200 arithmetic answers under two error rates and asserted at most 16 differed (so the exact test would run); with a different seed there were 31 differences. Cut to the first 70 samples, which keeps the exact enumeration and still has both wins and losses.

**Tools added**
- No new dependencies. The gate is built on day 8's `paired_permutation_test`, `paired_bootstrap_ci`, `holm_adjust` and `minimum_detectable_effect`.
- GitHub Actions job summaries (`$GITHUB_STEP_SUMMARY`), so the gate table shows up on the PR's checks page without downloading logs.

**Numbers** (simulation, no model involved; `python scripts/simulate_gate.py --trials 1000`, 190 s on 2 vCPUs, Intel Xeon, Python 3.13.18, numpy 2.5.3; baseline accuracy 0.85, 10% discordance, alpha 0.05; Monte Carlo SE about 0.007 near 0.05)
- `no_significant_drop`, false-fail rate with no real drop: 0.011 (n = 50), 0.026 (n = 200), 0.043 (n = 1000).
- Detection of a 5-point drop: 0.120, 0.687, 1.000. Of an 8-point drop: 0.360, 0.980, 1.000.
- The gate's predicted 80%-power drop: about 0.11, 0.055 and 0.025. Measured power at 0.02 and 0.03 for n = 1000: 0.584 and 0.926.
- `non_inferior`, margin 0.03, false-pass rate (true drop 0.03): sign-flip 0.054, 0.051, 0.043; bootstrap lower bound 0.113, 0.048, 0.038. Unchanged system passes: sign-flip 0.143, 0.392, 0.896; bootstrap 0.245, 0.371, 0.883.
- CI suite (`configs/arithmetic_sim.yaml`, synthetic data, simulated model): baseline exact match 0.910, char similarity 0.918. With `error_rate=0.15`: exact match 0.875 (7 new errors), one-sided p = 2^-7 = 0.0078, gate fails; char similarity drop 0.0325, non-inferiority p = 0.076 against the 0.05 margin, also fails.
- No real model was called today (no API keys or model weights reachable from this environment).

## Day 10 (2026-12-23): static HTML report

**Built**
- `llmeval.report`, split into a data step and a rendering step:
  - `build_report(run, baseline=None, slice_by=None, ...)` returns a pydantic `Report`: every aggregate with a 95% CI (Wilson for 0/1 metrics, BCa bootstrap otherwise), per-slice breakdowns, the k lowest-scoring samples per metric, and with a baseline the paired comparison from `compare_runs` plus the k samples that dropped the most.
  - Slices: keys are picked automatically (scalar values, 2 to 12 levels, not one level per sample, missing values get a "(missing)" level) or named with `--slice-by`. Each level gets a mean, a CI and a test against the rest of the run; the p-values are Holm-adjusted across every slice test in the report. For a two-level key, "a vs rest" and "b vs rest" are the same test, so it is run once and counted once.
  - Worst samples break ties in run order and record how many samples share the cut-off score, so a list of 5 out of 25 zeros is labelled as such.
  - `render_html(report)`: one self-contained file, inline CSS and SVG interval plots, collapsible sample cards with the judge's reasoning or the faithfulness claim table (verdict, evidence quote, whether the quote was found), a filterable table of all samples, light and dark mode. No template engine.
- `llmeval.stats.two_sample_permutation_test`: unpaired permutation test on the difference of means, exact enumeration up to 200,000 label splits, Monte Carlo above with the (count + 1) / (B + 1) estimate.
- `llmeval report RUN [--baseline B] [--slice-by K ...] [--no-slices] [--worst K] [--json] [-o FILE]`, default output `RUN/report.html`.
- `SampleResult` now carries the sample's `metadata` (default empty, so older runs still load), which is what makes slicing possible.
- The arithmetic CI dataset rows are tagged with `op` (add/subtract) and `regroup` (carry or borrow needed). Same questions and answers, so the baseline scores are unchanged (exact match 0.910, char similarity 0.918); the baseline run was regenerated from a clean commit because the dataset hash changed.
- CI: the `locked` job builds a report for each example run; the `eval-gate` job builds the report against the baseline and uploads it as the `eval-report` artifact, also when the gate fails.
- Tests went from 614 to 645.

**Learned**
- Slicing found a bug from day 7 before it found anything about a model. `rag_mini.jsonl` stores its tags as `"metadata": {"topic": ...}`, and the loader put every unknown field into metadata, so the sample's metadata was `{"metadata": {"topic": "landmarks"}}`. Nothing read it until today, so nothing failed. The loader now merges a nested `metadata` object (a top-level key wins) and rejects one that isn't an object, and a CSV cell can hold it as JSON.
- An untested slice difference is a trap. On the CI suite the regroup slice scores 4.2 points below the rest on exact match (0.886 vs 0.929, n = 88 vs 112). It reads like "the model struggles with carrying", but the raw permutation p is 0.33 and the simulated model picks its errors from a hash of the prompt, so it cannot depend on carrying. This is why the report puts the test next to every slice difference.
- With unequal group sizes, a two-sided permutation p-value is not uniquely defined. Mine counts splits with |difference| at least as large as observed; scipy's `permutation_test` doubles the smaller one-sided p. On one 7-vs-6 example they gave 0.160 and 0.173. Both are valid; the tests compare one-sided p-values, which agree with scipy's exact test to 1e-12.
- Model outputs and judge rationales end up in the HTML, so the report is an injection surface. Everything is escaped, and the page also carries a Content-Security-Policy (`default-src 'none'`, the one inline script allowed by its sha256 hash), so a missed escape still could not run a script or load anything. A test writes `<script>` and an `onerror` image into an output, a rationale, a claim and a metadata value, and checks none survive.
- The first version expanded every drill-down card, and the 200-sample report was 12,700 pixels tall. Collapsing cards to a one-line summary (id, score, other scores) made it scannable; I found this only by taking a screenshot with Playwright, not from the tests.

**Tools added**
- No new runtime dependencies. `html.escape` and f-strings instead of Jinja2, to keep the core install at four packages.
- `actions/upload-artifact@v4` in CI, so every PR has a downloadable report.
- Playwright (already in the environment) to screenshot reports and check the filter script runs with no console errors under the CSP. Not a project dependency.

**Numbers** (no model involved; 2 vCPUs, Intel Xeon 2.10 GHz, Python 3.13.18)
- Report build time, synthetic 0/1 scores, 3 slice keys with 3, 5 and 8 levels (16 tests): 0.38 s for 200 samples, 2.85 s for 1,000, 13.3 s for 5,000. Rendering is 1 to 11 ms; the rest is 10,000 permutations per test. HTML size 0.03, 0.12 and 0.56 MB.
- CI suite baseline slices (exact match): add 0.915 (n = 94) vs subtract 0.906 (n = 106), raw p = 1.0; regroup 0.886 (n = 88) vs no regroup 0.929 (n = 112), raw p = 0.33, Holm p = 1.0.
- Planted regression (`error_rate=0.15`) in the report: exact match -0.035, char similarity -0.0325, two-sided paired p = 0.0156 each (7 of 7 changed samples got worse, 2/2^7), Holm 0.031. The drops section lists 5 of the 7 samples that went from right to wrong and says 7 share that drop. The gate still exits 3.
- No real model was called today (no API keys or model weights reachable from this environment). Experiments start tomorrow and need either an API key or the Colab notebook for the judge runs.

## Day 11 (2026-12-24): resampled power, and experiment 3 on real judge scores

**Built**
- `llmeval.stats.resampled`: `resampled_power`, `resampled_power_curve` and `resampled_mde`. Given the paired differences from a pilot, they draw many datasets of size n, run the real sign-flip test on each (vectorised: one matrix product per block of trials instead of one test call per dataset) and count rejections, with a Wilson interval on the estimate. `shift=0.0` gives the false positive rate on data shaped like the pilot. The same random numbers are reused for every effect, so a power curve is smooth and the MDE can be found by bisection.
- Two ways to move a pilot to a different mean (`effect_model`): `shift` (add a constant) and `tilt` (exponential tilting: reweight the observed values so their weighted mean is the target, values never move). `auto` tilts when there are at most 20 distinct values. Two-sided MDE searches follow the sign of the pilot mean.
- `llmeval power A B --resample TRIALS` adds a resampled MDE column next to the normal-formula one; shows `n/a` where no effect is reachable (for example n = 3, where no sign-flip p can drop below 0.05).
- `scripts/sample_size_power.py` and `experiments/sample_size_power/`: experiment 3 on the published AlpacaEval 2.0 judge annotations (GPT-4 Turbo judge, 805 instructions, 18 models, 153 pairs), pinned to an upstream commit and sha256-checked, with a load check that all 18 win rates match the leaderboard to 1e-9.
- Tests went from 645 to 679.

**Learned**
- The experiment found a flaw in the code I wrote for it the same morning. The first version moved a pilot to a new mean by shifting every difference. For the judge's hard verdicts 46% to 92% of differences are exactly 0 (both models win or both lose against the reference), and shifting turns each of those into a small non-zero difference. The sign-flip test then sees n informative pairs instead of a few dozen, and the shifted version reported a perfect 0.052 false positive rate at n = 50 where the test, run on the real tie structure, rejects 0.023 of the time. Exponential tilting keeps the support, and reproduced on real data the conservativeness day 8 found in simulation.
- Then a second check pushed back on the fix. Tilting is better at the pilot's own comparison, but in practice the pilot is a different comparison. Predicting one real pair's power from another pair with the same baseline (n = 100 and 200; 924 predictions for the judge probability, 1,091 for hard verdicts), tilting had the lowest error in 6 of 8 cells and was far better for hard verdicts when predicting a larger gap (0.045 against 0.097 for the formula), but worse for hard verdicts at n = 100 with a smaller gap (0.059 against 0.045). The larger error source is the pilot's spread: a bigger gap comes with more discordant items. My first cross-pair check only predicted smaller gaps from bigger ones, which made tilting look worse than the formula everywhere; adding the other direction changed the conclusion.
- A typo-level mistake the code caught: I first typed the published win rates into the script by hand to use as a load check, and the check failed on one of them (22.56990 computed against 22.57187 typed). The values now come from the leaderboard CSV and match to 1e-9. Lesson: a reference value I typed is not a reference value.
- Floating-point residue: centring a constant array (0.2 everywhere) leaves a mean around 1e-17, and the t-test path read that as a perfectly consistent non-zero effect with power 1.0. Fixed with a tolerance relative to the data's magnitude; a test pins it.
- One full test run failed once (672 passed, 1 failed) right after the first commit and then passed 9 times in a row. I could not reproduce it and did not identify the test; noting it here in case it is a timing-sensitive test that shows up again in CI.

**Tools added**
- No new dependencies. Exponential tilting is about 40 lines on top of numpy (bisection on lambda with a log-sum-exp for stability).
- AlpacaEval 2.0 annotations from GitHub (`raw.githubusercontent.com`, pinned commit and sha256), downloaded by the script into `data/external/` and not committed.

**Numbers** (real judge outputs, no model called by me; `python scripts/sample_size_power.py --download`, 1,419 s on 2 vCPUs, Intel Xeon 2.80 GHz, Python 3.13.18, numpy 2.5.3, seed 0)
- Smallest gap detectable with 80% power (median resampled MDE over 153 pairs, win-rate points), judge probability / hard verdict: n = 50: 15.5 / 21.2; n = 100: 11.0 / 14.0; n = 200: 7.8 / 9.6; n = 400: 5.5 / 6.7; n = 805: 3.9 / 4.7.
- Normal formula vs resampled power at each pair's own gap: judge probability, mean difference 0.000 at every n (largest 0.069 at n = 50); hard verdict, formula optimistic by 0.062 on average at n = 50 (largest 0.215), 0.030 at n = 100, 0.002 at n = 805. Resampled/formula MDE for hard verdicts: 1.12 at n = 50, 1.06 at n = 100.
- False positive rate (nominal 0.05): judge probability 0.051 at n = 50 (0.060 for the 12 pairs with skewness above 1), 0.050 at n = 805; hard verdict, tilted, 0.023 at n = 50 and 0.045 at n = 805.
- Hard verdicts need 1.48 times as many prompts as the judge's probability for equal power (median, IQR 1.38 to 1.61, 145 pairs). Pairing: unpaired variance is 1.79 times the paired variance (median, range 1.10 to 3.51).
- Gap bins: 0 of 9 pairs under 2 points apart are significant on all 805 prompts; 19 of 19 pairs 2 to 5 points apart are, with a median required n of 638. Llama-3.1-70B vs 405B: 0.02 points apart, p = 0.98. GPT-4o vs GPT-4o-mini (6.7 points): power 0.25 at n = 50, 0.43 at 100, 0.74 at 200, 0.95 at 400.
- Single-model 95% CI half-width at n = 100: 7.9 points at a 57% win rate, 7.0 at 23%, 3.8 at 5%.
- No model was called today. Experiment 2 (SummEval expert ratings, offline metrics) is next; the G-Eval repository's `data/summeval.json` is reachable from here.

## Day 12 (2026-12-25): meta-evaluation statistics, and experiment 2 on SummEval

**Built**
- `llmeval.stats.correlation`, for the question "does this metric agree with people?". Scores come as (systems, inputs) grids.
  - `correlate(x, y, method)`: Pearson, Spearman and Kendall tau-b along the last axis, batched over any leading shape, NaN where a side is constant. `rankdata` gives average ranks for ties, vectorised with argsort plus two running maxima, so a batch of 1,000 resampled grids ranks in one call.
  - `level_correlation` and `meta_correlation`: summary level (per input across systems, averaged; inputs with a constant score skipped, as G-Eval's and SummEval's scripts do), system level (system means) and global. Percentile bootstrap that resamples systems, inputs or both (default both, after Deutsch et al. 2021).
  - `compare_correlations(a, b, human)`: paired permutation test (standardise both metrics, swap them cell by cell with probability 1/2), plus a bootstrap CI for the difference with both metrics on the same resamples.
- `scripts/summeval_correlation.py` and `experiments/summeval_metric_correlation/`: experiment 2. SummEval from the G-Eval repository (pinned commit, sha256 on all 5 files), scored with the harness's own metric classes (ROUGE-1/2/L, BLEU, F1, hashing embedding similarity, offline faithfulness against the source article). G-Eval's published GPT-4 outputs (20 samples per summary and dimension) serve as the judge column, and two controls: summary length, and the share of the summary's bigrams copied from the source.
- Tests went from 679 to 719: correlations against scipy on tied data, the summary-level skip rule, rounding residue treated as constant, interval coverage on a small simulation, a false positive smoke test for each swap unit, and the script's grid, parsing and judge handling on synthetic rows.

**Learned**
- The most interesting number turned out to be a confound. The offline lexical faithfulness check reached summary-level Kendall 0.382 on consistency, statistically tied with GPT-4 (0.418, Holm p = 0.78). That looked too good for a word-overlap check, so I added a control that only measures copying (share of summary bigrams found in the article). It scores 0.351, and the faithfulness check is tied with it too (p = 0.78). The two correlate at 0.45 within an article. In SummEval the consistent summaries are mostly the extractive ones, so the check is measuring extractiveness. Without the control I would have written up "a free check matches GPT-4 on consistency".
- The two kinds of bootstrap answer different questions, and the difference is large. Holding the 16 systems fixed and resampling only articles gives summary-level intervals 2.9 times narrower (median over 44 metric-dimension cells, range 1.9 to 5.4). The permutation test also conditions on these systems. So "ROUGE-L beats length on coherence" is significant for these 16 systems (Holm p = 0.008, CI [0.031, 0.186]) but not as a claim about systems in general (CI [-0.130, 0.333]). The write-up reports both intervals for every comparison instead of picking one.
- Checking the reproduction against the paper caught a gap I can't fully explain. The judge matches G-Eval's Table 1 within 0.02 Spearman on three dimensions, but fluency comes out at 0.507 against the published 0.455. I tested the obvious cause, G-Eval scoring unparseable samples as 0 where I drop them. With their rule it is 0.506, so that isn't it. It's recorded as unexplained. My ROUGE is lower than theirs, probably because they used 11 references per article and the G-Eval file has one.
- The first quick run crashed at the very end on `json.dumps`, because a count built from numpy booleans was an `np.int64`. Cheap to fix, but it would have cost a full run if it had happened on the long one. I now do a 100-resample dry run before every full run.
- A detail that matters for judges: one GPT-4 sample is an integer from 1 to 5, so within an article many summaries tie. Kendall tau-b discounts ties, so it barely separates one sample from the mean of 20 (+0.038 at most). Spearman separates them more (0.571 against 0.491 on coherence). Which correlation you report changes how much averaging seems to buy.

**Tools added**
- No new dependencies. Everything is numpy; scipy is only used in tests as the reference implementation.
- SummEval and G-Eval's GPT-4 outputs from GitHub (`raw.githubusercontent.com`, pinned commit and sha256), downloaded into `data/external/geval/` and not committed. Hugging Face is blocked from this environment, so the neural embedding model and BERTScore wait for the Colab notebook.

**Numbers** (real expert ratings and real published judge outputs, no model called by me; `python scripts/summeval_correlation.py --download`, 138.5 s on 2 vCPUs, Intel Xeon 2.10 GHz, Python 3.13.18, numpy 2.5.3, seed 0, 1,000 bootstrap resamples, 2,000 permutations; two runs identical)
- Summary-level Kendall tau, coherence / consistency / fluency / relevance: GPT-4 mean of 20: 0.463 / 0.418 / 0.457 / 0.453. One GPT-4 sample: 0.425 / 0.426 / 0.484 / 0.425. Best reference-overlap metric: 0.105 (ROUGE-L) / 0.141 (ROUGE-2) / 0.092 (ROUGE-1) / 0.192 (ROUGE-1). BLEU: 0.031 / 0.046 / 0.043 / 0.103. Offline faithfulness: 0.068 / 0.382 / 0.314 / 0.112. Copy rate: 0.167 / 0.351 / 0.261 / 0.134. Length: -0.003 / 0.057 / -0.021 / 0.103.
- The judge beats the best overlap metric by 0.357 on coherence and 0.261 on relevance (Holm p = 0.006, both CIs exclude 0 under both resampling schemes).
- System level (16 systems): judge Kendall 0.583 to 0.883, the only metric whose CI excludes 0 on all four dimensions. The median CI width of a system-level Kendall across all cells is 0.93.
- Reproduction against G-Eval's paper (summary-level Spearman): judge 0.571 / 0.500 / 0.507 / 0.564, published 0.582 / 0.507 / 0.455 / 0.547.
- Permutation test check on simulated null grids (16 systems, 100 inputs, 1,000 replications): false positive rate 0.044 at summary level and 0.029 at system level, nominal 0.05.
- Experiment 1 (judge position and verbosity bias) is next and needs model runs: a Colab notebook with a small open judge. The same notebook will add a sentence-encoder column to this experiment.

## Day 13 (2026-12-26): judge position and length bias, experiment 1 on real GPT-4 Turbo judgments

**Built**
- `llmeval.judges.order_effect`: position bias from judge data where the display order was randomized but each item was judged only once (the common, cheaper setup). Estimates mean score when shown first minus when shown second, within strata (one per model) and weighted by stratum size. `clusters` names the randomized unit: the p-value comes from re-randomizing whole clusters (a randomization test, no distributional assumption) and the CI from a bootstrap of whole clusters, "first" and "second" ones separately. Vectorised as matrix products over a (stratum x cluster) table of sums and counts, so 10,000 re-randomizations of 14,429 rows take a few seconds.
- `llmeval.stats.fixed_effects_slope`: OLS slope after absorbing any number of fixed effects (alternating projections, checked against a full dummy-variable regression to 1e-8), with CR1 cluster-robust standard errors checked against a hand-built sandwich. Raises when the slope isn't identified. Plus `t_ppf` (Student t quantile without scipy, checked against scipy to 1e-7).
- `scripts/judge_bias.py` and `experiments/judge_bias/`: experiment 1, part 1. AlpacaEval randomizes which answer the judge sees first but stores only the un-swapped preference. The order can be recovered: the judge's stored log-probabilities give P(first label), and the stored preference equals `2 - P(m)` if the reference was shown first or `1 + P(m)` if the model was. Recovered for 14,429 of 14,490 judgments.
- `scripts/alpaca_eval_data.py`: the pinned, checksummed AlpacaEval loader now shared by experiments 1 and 3 instead of living inside one script.
- `scripts/judge_bias_open.py` and `notebooks/judge_bias_open_judge.ipynb`: experiment 1, part 2, for a Colab T4. Qwen2.5-1.5B-Instruct judges 200 MT-Bench human-judgment pairs in both orders; then the answer the experts rejected is padded with a restatement of its own first three sentences and judged again (a causal length test); plus Cohen's kappa against the expert majority. Runs end to end offline with scripted judges, which is how the tests cover it.
- Tests went from 719 to 760: planted position effects recovered, null calibration, confounding removed by strata, a cluster-randomized simulation where the row-level test rejects over 25% of the time and the clustered one under 10%, fixed-effects slopes against dummy regression, cluster-robust calibration, order recovery on synthetic log-probs, and the open-judge pipeline with an always-first judge and an always-longer judge.

**Learned**
- My first analysis was wrong by a factor of three in its uncertainty. I treated the 14,429 judgments as 14,429 coin flips and got a CI of [-0.241, -0.222] for the position effect. The per-model "share shown first" looked suspiciously identical (50.3% to 50.6% for all 18 models), while the per-dataset shares varied from 42% to 61%. Checking showed AlpacaEval flips the coin once per instruction and reuses it for every model: all 805 instructions have one order across all 18 models. So there are 805 randomized units, not 14,429. I added `clusters` to `order_effect`; the CI became [-0.261, -0.200], about three times wider. The point estimate doesn't change, only how sure we can be. The test I added for this simulates exactly that design.
- The finding itself surprised me: this GPT-4 Turbo judge prefers the second answer, by 23 points of win rate on average and 40 points for gpt-4o, whose answers are closest to the reference's quality. I checked it independently of my order recovery: the judge's raw probability for the first label averages 0.382 over all judgments, which can't be produced by a balanced coin and an unbiased judge. It doesn't distort the leaderboard (at most 0.15 points) only because every model gets the same balanced coin flips.
- Position and label are confounded in this prompt (first is always "m", second always "M"), so "prefers the second answer" could partly be "prefers the token M". Noted as a limitation; separating them needs new judge calls.
- Length can only be studied observationally here. Adding model and instruction fixed effects shrank the length slope from +12.3 to +9.3 points per doubling, so about a quarter of the raw association was "stronger models write longer". The rest is still not proof of a bias, which is why the notebook pads answers instead.

**Tools added**
- No new dependencies. Fixed effects and the cluster-robust sandwich are about 60 lines of numpy; the randomization test reuses the bootstrap module's interval type.
- Colab notebook (needs `transformers`, `torch`, `datasets` there, already in the `hf` extra plus `datasets`). Hugging Face is blocked from this environment, so the MT-Bench data and the model only exist on Colab.

**Numbers** (real judge outputs, no model called by me; `python scripts/judge_bias.py --download`, 7.7 s on 2 vCPUs, Intel Xeon, Python 3.13.18, numpy 2.5.3, seed 0, 10,000 re-randomizations, 2,000 bootstrap resamples; two runs identical)
- Position effect (model shown first minus shown second, averaged over 18 models): soft score -0.232 [-0.261, -0.200], hard verdict -0.247 [-0.279, -0.213], p = 0.0001 (the floor for 10,000 re-randomizations). Mean score 0.164 when shown first, 0.395 when shown second.
- Per model: from -6.2 points (llama-2-7b-chat, win rate 4.9%) to -40.5 (gpt-4o, 51.3%), all 18 significant after Holm. Kendall tau 0.78 between the effect size and how close the model is to a 50% win rate.
- By source dataset: from -10.2 [-17.6, -3.4] (koala) to -31.6 [-37.7, -25.6] (selfinstruct).
- Leaderboard: re-balancing the order to exactly 50/50 moves each win rate by at most 0.15 points and reorders no pair. Always-first vs always-second rankings: Kendall 0.88, up to 3 places apart.
- Length (win-rate points per doubling of model/reference length): +12.3 [+10.8, +13.8] raw, +10.5 [+8.9, +12.1] with model fixed effects, +9.3 [+8.2, +10.3] with model and instruction fixed effects (cluster-robust by instruction). Positive in all five source datasets.
- Part 2 (open judge, padding intervention, kappa vs MT-Bench experts) has no numbers yet; it needs the Colab run.

## Day 14 (2026-12-27): scoring external outputs, packaging, design and API docs

**Built**
- `llmeval.outputs`: `score_outputs(samples, predictions, metrics)` scores outputs that were produced outside the harness (an agent loop, a fine-tuned model on Colab) and returns the same `RunResult` as `run_eval`, so saving, `compare`, `gate` and `report` work unchanged. `load_predictions` reads a JSONL of `{"id", "output"}` rows (aliases `sample_id`, `prediction`, `response`; optional `error`, `latency_s`, token counts) and names the file and line on every problem. Rules: a row with `error` scores 0; a sample with no row raises, or scores 0 with `on_missing="zero"`; ids not in the dataset raise; duplicate ids raise. Latency and token stats are filled in when the rows carry them, throughput only when the wall time is known.
- `score_from_config` and `llmeval score CONFIG --predictions FILE [--missing zero]`: same dataset selection and metrics as `llmeval run`, and the manifest gets a new optional `predictions` block (absolute path, sha256, rows, missing count). Old runs still load. A new `external:<name>` spec names a system with no client; `llmeval run` on it exits 2 and says to use `score`.
- `runner.assemble_result`, factored out of `run_eval`, so both paths build results the same way.
- Packaging: `py.typed`, an MIT `LICENSE` file, SPDX license metadata (`license = "MIT"`, setuptools 77+), classifiers and project URLs. A new CI job builds the wheel and sdist, runs `twine check --strict`, installs the wheel into a clean venv outside the checkout and runs `llmeval score` from it.
- `tests/test_public_api.py`: pins the names multi-agent-system and llm-finetuning-lab will import, checks every `__all__` is sorted and resolvable, every exported function has a docstring and a return type, every exported class has its own docstring, `__version__` matches the installed metadata, and `py.typed` ships.
- `examples/score_agent_outputs.py` (two simulated agents scored from their outputs, Wilson CIs, paired bootstrap CI, sign-flip test, gate check) and `examples/custom_metric_and_report.py` (a class metric and a function metric registered by name, used from a config override, HTML report). Both are run by `tests/test_examples.py` and the CI smoke job, and ruff now lints `examples/`.
- `docs/DESIGN.md` (goals, layer diagram, every major decision with the alternative and why it lost, known limitations) and `docs/API.md` (the public API by package, the predictions file format, error classes and exit codes, the stability policy).
- README: a results section with the three experiments' headline numbers up front, an architecture diagram, a section on `llmeval score`, and the design notes now point to DESIGN.md.
- The CLI exits cleanly when its output is piped into something that closes early (`llmeval score ... | head -1` printed a `BrokenPipeError` traceback after the run had already been saved).
- Tests went from 760 to 821.

**Learned**
- The public API test found 20 exported functions and 23 exported classes with no docstring of their own, including `load_dataset`, `load_run`, `wilson_ci` and `PointwiseJudge`. The pydantic models were the sneaky part: `inspect.getdoc` returns `BaseModel`'s long inherited docstring for them, so a naive check passes. The test reads the class's own `__dict__["__doc__"]` instead.
- `python -m build` printed a deprecation warning that becomes a hard failure in setuptools after 2027-02-18: `license = { text = "MIT" }` (a TOML table) and the `License ::` classifier are deprecated in favour of an SPDX string plus `license-files`. Fixed now rather than finding out from a broken CI run in February. The wheel now carries `licenses/LICENSE` in its metadata.
- The broken-pipe fix took two tries, and CI caught the second problem. My first fix caught `BrokenPipeError` inside the command, and its test passed here but failed on all five CI jobs with exit code 120. The difference was buffering: this environment sets `PYTHONUNBUFFERED=1`, so every print hit the closed pipe immediately and was caught; on CI, stdout to a pipe is block-buffered, the command finished cleanly, and the error came from the interpreter's final flush, outside my `try`. The CLI now flushes stdout inside the `try`, keeps the command's exit code when it had finished (a failed gate piped into `head` still exits 3), and exits 1 if the pipe closed mid-command. The tests run both ways with `PYTHONUNBUFFERED` set and unset, and the full suite now also runs here with it unset. (An earlier version of the test piped into `head -1`, which passed with or without any fix, because 8 lines fit in the pipe buffer; piping into `true`, which exits before Python starts, makes the pipe closed for certain.)
- The class-docstring check then failed on Python 3.10 only: there `inspect.isclass` is true for the typing alias `MetricFn = Callable[...]`. The check now only looks at classes defined in llmeval. I reran the whole suite on 3.10 locally before pushing the fix.
- Choosing how other systems hand over their outputs was the main design question. A "replay" model client keyed by prompt would have fitted the existing `run_eval` path with less code, but it would force an agent framework to reproduce llmeval's exact prompt strings. Keying on sample id and scoring directly is less coupled, and splitting generation from scoring made the whole module about 200 lines.
- In the agent example I first used Python's `hash()` to decide which samples fail. String hashing is randomized per process (`PYTHONHASHSEED`), so the example printed different numbers on every run. It uses `zlib.crc32` now, and two runs with different hash seeds give byte-identical output.

**Tools added**
- `build` and `twine` (CI only, not dependencies): build the sdist and wheel and validate their metadata the way PyPI would.
- No new runtime dependencies. The core install is still pydantic, httpx, numpy and PyYAML (13 packages in a clean venv with their own dependencies, plus llmeval and pip).

**Numbers** (2 vCPUs, Intel Xeon, Python 3.13.18)
- Test suite: 821 passed in 14.4 to 14.6 s (with and without `PYTHONUNBUFFERED`). Ruff clean on `src`, `tests`, `scripts`, `examples`.
- Wheel 177 KB, sdist 267 KB; installing the wheel into a fresh venv took 1.5 s and pulled 13 packages besides llmeval.
- `llmeval score` on the 8-row synthetic fixture: exact match 0.500 [0.215, 0.785], one errored row scored 0, latency p50 2.2 s and 3,673 input tokens read from the rows (the fixture's own numbers, not a measurement).
- No model was called today. The open-judge run (experiment 1, part 2) is still waiting for Colab.
