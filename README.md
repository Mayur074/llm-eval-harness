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
| Metric registry with plugin entry points; BLEU, ROUGE-1/2/L, embedding similarity | done |
| YAML run configs, `llmeval run` / `compare` CLI, run manifests, hash-pinned lock file | done |
| Async runner, rate limiting, cost and latency tracking | day 5 |
| LLM-as-judge, RAG evals, statistics, regression gates, HTML report | days 6 to 10 |

## Quick start

```bash
git clone https://github.com/Mayur074/llm-eval-harness
cd llm-eval-harness
pip install -e ".[dev]"
pytest
llmeval run configs/capitals_mock.yaml
```

For the exact versions CI tests against (hash-checked):

```bash
pip install --require-hashes -r requirements.lock && pip install --no-deps -e .
```

The lock is generated with `uv pip compile pyproject.toml --extra dev --universal --python-version 3.10 --generate-hashes -o requirements.lock` and resolves for Python 3.10 to 3.13.

```python
from llmeval import load_dataset, run_eval
from llmeval.models import MockClient

samples = load_dataset("data/samples/capitals.jsonl")
model = MockClient({"What is the capital of France?": "Paris"}, default="I don't know")

result = run_eval(model, samples, metrics=["exact_match", "f1"], dataset_name="capitals")
print(result.aggregates)   # {'exact_match': 0.125, 'f1': 0.125}
```

## Running from the command line

A run is described by one YAML file. This one runs offline with a mock model:

```bash
llmeval run configs/capitals_mock.yaml --dry-run   # validate config, data and metrics; show the first prompt
llmeval run configs/capitals_mock.yaml
```
```
run capitals-mock-20261217T124544Z-ca615e45: 8 samples, 0 errors, 0 cached, 0.01s
  exact_match  0.3750
  f1           0.3750
  rouge_l      0.3750
  emb_hashing  0.3874
saved to runs/capitals-mock-20261217T124544Z-ca615e45
```

```yaml
name: capitals-gpt4o-mini
model:
  spec: openai:gpt-4o-mini
  cache: ../.cache/llm.sqlite         # paths are relative to this file
dataset:
  path: ../data/samples/capitals.jsonl
  limit: 200
  shuffle: true                       # seeded random subset instead of the first 200
metrics:
  - exact_match
  - f1
  - name: embedding_similarity
    as: emb_hashing                   # result column name
    params: {embedder: hashing}
template_file: ../prompts/short_answer.txt   # or template: "Q: {input}\nA:"
params: {temperature: 0.0, max_tokens: 16}
seed: 0
```

Any value can be overridden without editing the file. Values are parsed as YAML, so numbers and booleans get their types; plain text that happens to contain a colon stays text.

```bash
llmeval run configs/capitals_openai.yaml --set params.temperature=0.7 --set params.seed=1 --set dataset.limit=50
```

Compare two runs (B against baseline A). Means are recomputed over the samples both runs scored, and the comparison warns when the runs are not like-for-like (different dataset contents, config changes other than the model, different or dirty commits):

```bash
llmeval compare runs/capitals-echo-... runs/capitals-mock-...
```
```
metric                          A        B     B - A  B wins  A wins  ties
--------------------------------------------------------------------------
emb_hashing                0.0157   0.3874   +0.3717       5       1     2
exact_match                0.0000   0.3750   +0.3750       3       0     5
```

Exit codes: 0 success, 1 the run or comparison failed, 2 a config or data problem you can fix. `llmeval metrics` lists available metrics, including plugins.

### What a run directory holds

```
runs/<name>-<UTC time>-<config hash>/
  config.yaml     resolved config (absolute paths, template inlined)
  manifest.json   git commit + dirty flag, config hash, dataset sha256, ids of the samples used,
                  seed, Python and package versions, timings, the exact command
  summary.json    aggregates and counts
  samples.jsonl   one scored sample per line
```

The directory is written under a temporary name and renamed when complete, so an interrupted run never leaves a partial result behind.

**Config hash.** Covers everything that can change a score (model spec and kwargs, params, template text, metrics and their params, dataset limit/shuffle, seed) and nothing that can't (run name, description, output and cache locations). The dataset is identified by its content hash in the manifest rather than its path, so moving a file doesn't change anything and editing one does.

**Two seeds.** `seed` drives the harness's own randomness (subset selection now, bootstrap resampling later). `params.seed` is the provider's sampling seed and only matters when `temperature > 0`. They are kept separate because setting a provider seed changes caching behavior and the Anthropic API doesn't accept one.

**No keys in configs.** A config with `api_key`, `token`, `secret` or `password` under `model.kwargs` is rejected. Keys come from the environment, so configs can be committed.

## Using a real model from Python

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
`openai-compat:<model>` with `base_url=` for vLLM, Ollama or llama.cpp servers, `echo`, and `mock:<name>` (canned `answers=`, for offline tests and demos).

The same thing from a config file, in Python:

```python
from llmeval import load_config, run_from_config, save_run

record = run_from_config(load_config("configs/capitals_openai.yaml", overrides=["dataset.limit=4"]))
print(record.result.aggregates, record.manifest.config_hash[:12])
save_run(record)
```

`make_client` stacks the wrappers as `Cached(Retrying(backend))`, so a cache hit never touches the network or the retry loop.

## Metrics

| Name | What it measures | Needs |
|------|------------------|-------|
| `exact_match` | normalized string equality, best over references | references |
| `f1` | SQuAD token F1 (multiset overlap) | references |
| `bleu` | smoothed sentence BLEU, 13a tokenization, multi-reference | references |
| `rouge_1`, `rouge_2`, `rouge_l` | ROUGE-N / ROUGE-L F-measure, best over references | references |
| `embedding_similarity` | cosine to the closest reference, clipped to [0, 1] | references, an embedder |

Every metric returns a float in [0, 1] per sample. BLEU and ROUGE are written from scratch and tested against `sacrebleu` and `rouge-score`: on 6,000 synthetic pairs (`python scripts/check_metric_agreement.py --seed {0,1,2}`), the largest difference was 1.1e-16 for BLEU and exactly 0 for ROUGE.

```python
from llmeval import run_eval
from llmeval.metrics import get_metric, list_metrics

print(list_metrics())
result = run_eval(model, samples, metrics=[
    "f1", "rouge_l",
    get_metric("embedding_similarity", embedder="st:sentence-transformers/all-MiniLM-L6-v2"),
])
```

`embedder="hashing"` uses character n-gram feature hashing instead of a neural model. It needs no download and is deterministic, but it only measures surface overlap, so treat it as a test double or a lexical baseline. Real embeddings need `pip install -e ".[embeddings]"`.

**Checked before any model call.** Each metric declares the sample fields it reads (`references`, `context`). `run_eval` checks every sample against every metric first and raises one `MetricRequirementError` listing all the gaps, so a typo in a dataset costs nothing.

**Scored in batches.** The runner gives each metric all successful predictions at once (`score_batch`), so embedding similarity makes one encoder call per run, and LLM judges will be able to batch and run concurrently later. Scores outside [0, 1], NaN or the wrong count raise `MetricError` naming the metric.

### Adding a metric

```python
from llmeval.metrics import Metric, MetricInput, Requirement, register_metric

@register_metric("answer_length_ok")
class AnswerLengthOk(Metric):
    name = "answer_length_ok"
    requires = frozenset()          # reads nothing but the prediction

    def __init__(self, max_words: int = 50) -> None:
        self.max_words = max_words

    def score(self, item: MetricInput) -> float:
        return float(len(item.prediction.split()) <= self.max_words)
```

Another package can ship metrics without touching this repo by declaring an entry point:

```toml
[project.entry-points."llmeval.metrics"]
answer_length_ok = "my_pkg.metrics:AnswerLengthOk"
```

Plugins load lazily, the first time a name isn't found. A plugin that fails to import is logged and skipped, and a plugin can't replace a built-in name.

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
- **Mean sentence BLEU is not corpus BLEU.** The runner averages per-sample scores (that's what the bootstrap will resample later), so `bleu` in a run is mean smoothed sentence BLEU. `corpus_bleu()` is there when you need the single corpus number for comparison with papers.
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
  config.py       RunConfig (YAML, validated), --set overrides, template checks, config hash
  manifest.py     RunManifest, git info, package versions, seeding, hashing
  experiment.py   run_from_config(), plan_run() for dry runs, seeded subset selection
  store.py        save_run/load_run: one plain-text directory per run, written atomically
  compare.py      paired comparison of two runs, with like-for-like warnings
  cli.py          llmeval run | compare | metrics
  metrics/
    base.py       Metric interface, MetricInput, Requirement, score and requirement checks
    registry.py   MetricRegistry, register_metric/get_metric, entry-point plugins
    text.py       exact match, token F1
    bleu.py       13a tokenizer, sentence and corpus BLEU
    rouge.py      ROUGE-N, ROUGE-L (LCS)
    embedding.py  Embedder protocol, hashing and sentence-transformers embedders
  models/
    base.py       ModelClient interface, GenerationParams, Completion, MockClient, EchoClient
    errors.py     error taxonomy, HTTP status mapping, Retry-After parsing
    retry.py      RetryPolicy, RetryingClient
    cache.py      cache_key, DiskCache (SQLite), CachedClient
    openai_client.py, anthropic_client.py, hf_client.py
    factory.py    make_client("provider:model")
tests/
configs/          example run configs (mock, OpenAI, local Qwen)
prompts/          prompt templates
scripts/          cache benchmark, BLEU/ROUGE agreement check
data/samples/
requirements.lock pinned, hash-checked dependency versions
.github/workflows/ci.yml
```

## License

MIT
