# llm-eval-harness

A small, modular evaluation harness for LLM applications. You point it at a dataset and a model, and it gives you per-sample scores and aggregate metrics you can track over time.

I'm building it in public over two weeks. The plan is in [ROADMAP.md](ROADMAP.md), and daily notes are in [PROGRESS.md](PROGRESS.md).

## Why

Most LLM projects get judged by "it looked fine when I tried a few prompts." That breaks the moment you change a prompt, swap a model, or add retrieval. This harness aims to make evaluation boring and repeatable:

- load a dataset (JSONL or CSV)
- run any model behind one interface
- score with lexical metrics, embedding similarity, LLM-as-judge and RAG metrics
- compare runs and catch regressions before they ship

## Status

| Area | State |
|------|-------|
| Dataset loading (JSONL, CSV, field aliases) | done |
| Exact match, token F1 (SQuAD-style normalization) | done |
| Runner with per-sample error capture | done |
| API clients (OpenAI, OpenAI-compatible, Anthropic) and local Hugging Face client | done |
| Retries (capped exponential backoff, full jitter, Retry-After), SQLite response cache | done |
| CI: ruff + pytest on Python 3.10 to 3.13 | done |
| BLEU, ROUGE-L, embedding similarity | day 3 |
| CLI + YAML configs | day 4 |
| LLM-as-judge, RAG evals, regression tests, HTML report | days 6 to 10 |

## Quick start

```bash
git clone https://github.com/Mayur074/llm-eval-harness
cd llm-eval-harness
pip install -e ".[dev]"
pytest
```

```python
from llmeval import load_dataset, run_eval
from llmeval.models import MockClient

samples = load_dataset("data/samples/capitals.jsonl")
model = MockClient({"What is the capital of France?": "Paris"}, default="I don't know")

result = run_eval(model, samples, metrics=["exact_match", "f1"], dataset_name="capitals")
print(result.aggregates)   # {'exact_match': 0.125, 'f1': 0.125}
```

## Using a real model

API keys come from environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) and are never written to disk.

```python
from llmeval import load_dataset, run_eval
from llmeval.models import GenerationParams, make_client

samples = load_dataset("data/samples/capitals.jsonl")
model = make_client("openai:gpt-4o-mini", cache_path=".cache/llm.sqlite")
result = run_eval(model, samples, params=GenerationParams(max_tokens=32))
print(result.aggregates, result.n_cached)
```

Specs: `openai:<model>`, `anthropic:<model>`, `hf:<hub id>` (local, needs `pip install -e ".[hf]"`),
`openai-compat:<model>` with `base_url=` for vLLM, Ollama or llama.cpp servers, and `echo`.

`make_client` stacks the wrappers as `Cached(Retrying(backend))`, so a cache hit never touches the network or the retry loop.

## Dataset format

One JSON object per line (or one CSV row):

```json
{"id": "cap-5", "question": "What is the capital of India?", "references": ["New Delhi", "Delhi"]}
```

- `input`, `question` or `prompt`: the model input (required)
- `references`, `reference`, `answers` or `answer`: one or more correct answers
- `context`: retrieved passages (used by the RAG metrics later)
- any other field is kept in `metadata`

## Design notes

- **Best-of-references scoring.** If a sample lists several valid answers, it gets the score of its best match, the same way the SQuAD evaluation script does it.
- **Errors count as zeros.** If a model call fails, the error is recorded on that sample and it scores 0. A failure should lower the average, not disappear from it.
- **Offline tests.** `MockClient` returns canned answers and the API clients are tested against `httpx.MockTransport`, so the whole suite runs without API keys or network access.
- **One error taxonomy.** Every backend maps its failures to `RetryableError` (429, 408, 5xx, timeouts, dropped connections) or a fatal `ModelError` (bad key, bad request, unparseable body). The retry loop only looks at that one flag.
- **Retries respect the server.** Delays use capped exponential backoff with full jitter, but never come back sooner than the server's `Retry-After`. If the server asks for more than `max_retry_after` (60 s by default, e.g. a daily quota), the call fails at once instead of hanging the run.
- **Raw HTTP instead of vendor SDKs.** One dependency (`httpx`), explicit control over what gets retried (SDKs have their own hidden retry loops that would stack with ours), and easy offline tests.
- **Sampled outputs are not cached by default.** Caching a `temperature > 0` call without a seed would freeze one random draw and hide variance. Greedy and seeded calls are cached. The Anthropic client refuses `seed` rather than ignoring it, since an ignored seed would make the cache treat random output as reproducible.

## Cache overhead

Measured with `python scripts/bench_cache.py` (MockClient, so this is harness overhead, not provider latency), Python 3.13, 2 vCPU Xeon 2.10 GHz, 1000 samples, 3 runs:

| | ms per sample |
|---|---|
| first run, including cache write | 0.22 to 0.30 |
| fully cached rerun | 0.047 to 0.054 |

With a simulated 50 ms model call, 200 samples took 10.27 s cold and 0.015 s cached.

## Project layout

```
src/llmeval/
  types.py        pydantic models: Sample, Prediction, SampleResult, RunResult
  datasets.py     JSONL/CSV loaders
  runner.py       run_eval(): predict, score, aggregate
  metrics/        exact match, token F1 (more coming)
  models/
    base.py       ModelClient interface, GenerationParams, Completion, MockClient, EchoClient
    errors.py     error taxonomy, HTTP status mapping, Retry-After parsing
    retry.py      RetryPolicy, RetryingClient
    cache.py      cache_key, DiskCache (SQLite), CachedClient
    openai_client.py, anthropic_client.py, hf_client.py
    factory.py    make_client("provider:model")
tests/
scripts/          benchmarks
data/samples/
.github/workflows/ci.yml
```

## License

MIT
