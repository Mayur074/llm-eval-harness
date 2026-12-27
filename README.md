# llm-eval-harness

A small, modular evaluation harness for LLM applications. You point it at a dataset and a model (or at outputs your own system already produced), and it gives you per-sample scores, aggregate metrics with confidence intervals, paired comparisons between runs, and a regression gate for CI.

Built over two weeks in December 2026. The plan is in [ROADMAP.md](ROADMAP.md), daily notes in [PROGRESS.md](PROGRESS.md), the design and its tradeoffs in [docs/DESIGN.md](docs/DESIGN.md), and the public API in [docs/API.md](docs/API.md).

## Why

Most LLM projects get judged by "it looked fine when I tried a few prompts." That breaks the moment you change a prompt, swap a model, or add retrieval. This harness aims to make evaluation boring and repeatable:

- load a dataset (JSONL or CSV)
- run any model behind one interface
- score with lexical metrics, embedding similarity, LLM-as-judge and RAG metrics
- compare runs with confidence intervals and paired significance tests, and catch regressions before they ship

## Results

Three experiments on public data with human labels or published judge outputs. Every number is from a script in `scripts/` that downloads pinned, checksummed data and writes `results.json`; each write-up gives the command, hardware, seed and runtime.

| question | data | finding |
|---|---|---|
| [Is the judge biased?](experiments/judge_bias/README.md) | AlpacaEval 2.0, 14,429 GPT-4 Turbo judgments, display order recovered from log-probabilities | The judge favours the answer it reads second: position effect -23.2 win-rate points [-26.1, -20.0], cluster-randomized test over 805 instructions, p at its floor of 0.0001. All 18 models are affected (-6.2 to -40.5 points). It doesn't move the leaderboard (at most 0.15 points) only because AlpacaEval randomizes the order. Answer length: +9.3 points per doubling [+8.2, +10.3] with model and instruction fixed effects (observational). |
| [Do the metrics agree with people?](experiments/summeval_metric_correlation/README.md) | SummEval, 1,600 summaries, expert ratings on 4 dimensions | Summary-level Kendall tau: GPT-4 judge 0.42 to 0.46, best overlap metric (ROUGE) 0.09 to 0.19, BLEU 0.03 to 0.10. Several overlap metrics can't be told apart from counting words once systems are resampled. The offline faithfulness check ties GPT-4 on consistency (0.382 vs 0.418) but also ties a plain copy-rate control (0.351): it measures extractiveness. |
| [How many samples do you need?](experiments/sample_size_power/README.md) | AlpacaEval 2.0, 18 models, 153 pairs on 805 instructions | Smallest gap detectable with 80% power: 11.0 win-rate points at n = 100, 7.8 at 200, 3.9 at 805 (judge probability). Hard verdicts need 1.48 times as many prompts as the judge's probability; unpaired comparison wastes a factor of 1.79. The normal formula is fine for continuous scores and optimistic for hard verdicts at n of 100 or less. |

Supporting measurements: the [offline faithfulness check on RAGTruth](experiments/ragtruth_lexical_baseline/README.md) (catches 77% of hallucinated sentences, precision 0.14, answer AUROC 0.681, below the 0.729 of answer length alone), [CI coverage and test size by simulation](experiments/stats_calibration/README.md), and the [gate's error rates](experiments/gate_operating_characteristics/README.md).

What is not done: the open-judge half of experiment 1 (Qwen2.5-1.5B on MT-Bench human judgments, a padding intervention for length, kappa against experts) is in `notebooks/judge_bias_open_judge.ipynb` and needs a Colab GPU run. Neural metrics for experiment 2 (sentence encoder, BERTScore) aren't written yet, since Hugging Face isn't reachable from where this was built. No numbers are reported for either.

## Architecture

```mermaid
flowchart LR
  CFG[YAML config] --> RUN[run_from_config]
  DS[dataset JSONL/CSV] --> RUN
  RUN --> CL["model client<br/>cache, retry, rate limit"]
  EXT[outputs from an agent<br/>or a Colab run] --> SC[score_outputs]
  CL --> SCORE[metrics: lexical, embedding,<br/>LLM judge, RAG]
  SC --> SCORE
  SCORE --> REC[(run directory<br/>config, manifest, samples)]
  REC --> CMP[compare: paired CIs, p-values]
  REC --> GATE[gate: CI pass/fail]
  REC --> REP[HTML report]
```

`llmeval.stats` (bootstrap, Wilson, permutation tests, power, correlation, Diebold-Mariano) sits underneath compare, gate and report, needs only numpy, and is imported directly by the other projects. More in [docs/DESIGN.md](docs/DESIGN.md).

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
| Concurrent runner, token-bucket rate limiting (RPM + TPM), latency percentiles, token cost, SQLite run index | done |
| LLM-as-judge: rubric scoring and pairwise comparison with order swapping, JSON repair, Cohen's kappa | done |
| RAG evals: claim-level faithfulness with quote checking, context recall and precision, answer relevance; LLM and offline variants | done |
| Statistics: bootstrap CIs (BCa, clustered), Wilson intervals, paired permutation test, Holm correction, power/MDE, Diebold-Mariano | done |
| Regression gates: two explicit rules, run-level checks, power report, CI job with a planted-regression self-test | done |
| Static HTML report: CIs, per-slice breakdowns with slice-vs-rest tests, worst samples with judge rationales, baseline diff | done |
| Meta-evaluation: metric-human correlation at summary and system level, two-way bootstrap, paired permutation test | done |
| Position bias from randomized single-order judge data (`order_effect`), fixed-effects slope with cluster-robust SEs | done |
| Experiments: sample size, metric vs human correlation, judge position and length bias (GPT-4 Turbo part done; open-judge part in a Colab notebook) | done / pending Colab |
| Scoring outputs made elsewhere (`score_outputs`, `llmeval score`), with the predictions file's hash in the manifest | done |
| Packaging: typed (`py.typed`), wheel built and installed in a clean venv in CI, public API pinned by tests, runnable examples | done |
| Docs: [DESIGN.md](docs/DESIGN.md), [API.md](docs/API.md) | done |

## Quick start

```bash
git clone https://github.com/Mayur074/llm-eval-harness
cd llm-eval-harness
pip install -e ".[dev]"
pytest
llmeval run configs/capitals_mock.yaml
```

From another project: `pip install "llmeval @ git+https://github.com/Mayur074/llm-eval-harness"`.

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
run capitals-mock-20261221T125650Z-c86085cc: 8 samples, 0 errors, 0 cached, 0.01s
                 mean  95% CI (n=8; Wilson for 0/1 metrics, else bootstrap)
  exact_match  0.3750  [0.1368, 0.6943]
  f1           0.3750  [0.1368, 0.6943]
  rouge_l      0.3750  [0.1368, 0.6943]
  emb_hashing  0.3874  [0.1300, 0.7550]
  8 model calls, concurrency 1, 144806.9 samples/s, 0 retries
  latency (model): p50 0.0 ms, p95 0.0 ms, max 0.0 ms over 8 calls
  tokens: 64 in, 17 out
saved to runs/capitals-mock-20261221T125650Z-c86085cc
```

The interval is the point of that output: 3 right out of 8 is consistent with a true accuracy anywhere from 14% to 69%.

The mock answers instantly, so the throughput and latency lines say nothing here. [Measured effect](#measured-effect) below has numbers with a simulated model latency.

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
concurrency: 8                        # model calls in flight at once (default 1)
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
metric                          A        B     B - A                95% CI       p  p (Holm)  B wins  A wins  ties
------------------------------------------------------------------------------------------------------------------
emb_hashing                0.0157   0.3874   +0.3717    [+0.1041, +0.7500]  0.1562    0.6250       5       1     2
exact_match                0.0000   0.3750   +0.3750    [+0.1250, +0.7500]  0.2500    0.7500       3       0     5
...
note: only 8 paired samples. The bootstrap CI is too narrow at this size and can exclude 0 when the exact test says otherwise; go by the p-value.
```

Each row has a paired bootstrap CI on B - A, a two-sided paired permutation p-value and the Holm-adjusted p-value across the metrics in the table (see [Statistics](#statistics)). `--confidence`, `--n-resamples` and `--seed` control the bootstrap.

How many samples would make that comparison conclusive? `llmeval power` uses the per-sample differences of two pilot runs:

```bash
llmeval power runs/capitals-echo-... runs/capitals-mock-... --sizes 50 200 1000
```
```
metric                        sd  MDE / CI half-width at n =
                                                50             200            1000
exact_match                0.518     0.205 / 0.143   0.103 / 0.072   0.046 / 0.032
```

With this spread of differences, 200 questions detect a 10-point accuracy difference with 80% power. With one run it reports only the CI half-width at each size.

List saved runs, newest first, from the run index (`--model`, `--name`, `--limit`, `--json`; `--rebuild` re-indexes the directories):

```bash
llmeval runs runs/ --model openai:gpt-4o-mini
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
runs/index.sqlite one row per run (model, dataset hash, config hash, commit, aggregates, p50/p95, cost)
```

The run directories are the source of truth; the index is derived from them and `llmeval runs --rebuild` recreates it. Aggregates are stored as JSON, so any metric is queryable without a schema change: `SELECT run_id, json_extract(aggregates, '$.f1') FROM runs ORDER BY 2 DESC`.

The directory is written under a temporary name and renamed when complete, so an interrupted run never leaves a partial result behind.

**Config hash.** Covers everything that can change a score (model spec and kwargs, params, template text, metrics and their params, dataset limit/shuffle, seed) and nothing that can't (run name, description, output and cache locations). The dataset is identified by its content hash in the manifest rather than its path, so moving a file doesn't change anything and editing one does.

**Two seeds.** `seed` drives the harness's own randomness (subset selection now, bootstrap resampling later). `params.seed` is the provider's sampling seed and only matters when `temperature > 0`. They are kept separate because setting a provider seed changes caching behavior and the Anthropic API doesn't accept one.

**No keys in configs.** A config with `api_key`, `token`, `secret` or `password` under `model.kwargs` is rejected. Keys come from the environment, so configs can be committed.

## Concurrency, rate limits and cost

```yaml
concurrency: 16
model:
  spec: openai:gpt-4o-mini
  rate_limit: {requests_per_minute: 500, tokens_per_minute: 200000}   # stay under your account's limits
  pricing: {input_per_mtok: 0.15, output_per_mtok: 0.60}              # USD per million tokens, from your price page
```

The client stack is `Cached(Retrying(RateLimited(backend)))`. Cache hits skip everything below them, so a rerun never waits on the limiter. The limiter sits inside the retry loop because every attempt, retries included, counts against the provider's limits.

Each limit is a token bucket. A request that can't go now reserves its share anyway and sleeps until the refill covers it, so waiting threads are served in arrival order and a request larger than the whole bucket still gets through. The TPM cost is estimated up front (prompt characters / 4 plus `max_tokens`) and corrected once the response reports real usage.

Every run gets `result.stats`, saved in `summary.json`:

- **Latency** for real model calls only (cache hits and errors excluded), in two views: `service` (time in the model, i.e. minus time spent in the rate limiter and retry backoff) and `end_to_end` (what the caller waited). p50, p95, p99, mean, max, using linear interpolation; below about 20 calls, p95 is close to the max.
- **Tokens** spent, plus the tokens served from cache.
- **Cost** (only if `pricing` is set): what this run spent and what it would cost with a cold cache. There is no built-in price table, because prices change and a stale one would print wrong numbers with confidence.
- Retries and wait time, including for samples that failed after all retries.

`concurrency`, `rate_limit` and `pricing` are left out of the config hash: they change speed and cost, not outputs, so a run at concurrency 16 compares cleanly against one at 1.

From async code (for example an agent loop), `await arun_eval(...)` runs the evaluation in a worker thread so the event loop stays free.

### Measured effect

`python scripts/bench_concurrency.py --n 200 --seed {0,1,2}`. The model is simulated: each call sleeps for a log-normal time (median 50 ms, sigma 0.5), so these numbers show harness behavior, not provider latency. Python 3.13, 2 vCPU x86_64.

| concurrency | wall time (s), seeds 0/1/2 | speedup | model p50 / p95 (ms), seed 0 |
|---|---|---|---|
| 1 | 11.48 / 11.25 / 11.56 | 1.0 | 52.6 / 112.9 |
| 4 | 2.90 / 2.86 / 3.00 | 3.9 to 4.0 | 52.7 / 112.8 |
| 16 | 0.75 / 0.76 / 0.87 | 13.3 to 15.2 | 52.5 / 112.8 |
| 64 | 0.25 / 0.28 / 0.33 | 34.9 to 45.3 | 52.5 / 112.9 |

Model latency stays flat as concurrency grows, which is the point of separating it from wait time. At 64 the speedup falls short of 64 because 200 samples is only about three waves and the last wave waits on the slowest calls.

Against a simulated server that allows 20 requests/s and answers 429 above that (concurrency 32, default retry policy of 4 attempts):

| | wall time (s) | 429s | retries | samples failed | end-to-end p95 (ms) |
|---|---|---|---|---|---|
| retries only | 7.7 to 8.3 | 438 to 446 | 375 to 391 | 55 to 63 of 200 | 2484 to 2672 |
| client limiter (95% of the limit) + retries | 10.3 to 10.5 | 0 | 0 | 0 | 1732 to 1746 |

Relying on retries alone looks faster, but only because about 30% of the samples gave up after four 429s and finished early. Those samples score 0, so the run's metrics would be wrong. With the limiter, every sample completes at the allowed rate.

## Scoring outputs made elsewhere

An agent loop, a fine-tuned model generating on a Colab GPU, or another team's system often produces its outputs itself. Write them as JSONL, one line per sample, and score them with the same metrics, statistics and gates:

```bash
llmeval score configs/capitals_external.yaml --predictions data/samples/capitals_predictions.jsonl
```
```
run capitals-external-20261227T124601Z-d2199e46: 8 samples, 1 errors, 0 cached, 0.01s
                 mean  95% CI (n=8; Wilson for 0/1 metrics, else bootstrap)
  exact_match  0.5000  [0.2152, 0.7848]
  f1           0.5417  [0.2500, 0.8750]
  rouge_l      0.5357  [0.2321, 0.8750]
  8 model calls, concurrency 1, 0 retries
  latency (model): p50 2200.0 ms, p95 2950.0 ms, max 3100.0 ms over 7 calls
  tokens: 3673 in, 353 out
```

The predictions file in that example is a hand-written synthetic fixture. Each line is `{"id": ..., "output": ...}`, optionally with `error`, `latency_s`, `input_tokens`, `output_tokens`. A line with an `error` scores 0, like a failed model call. A sample with no line is an error unless you pass `--missing zero`, which scores it 0, so a system can't raise its score by skipping hard questions. Ids that aren't in the dataset are an error. The config's `model.spec` names the system (`external:<name>`, or a real spec if the model ran on another machine), and the run manifest records the predictions file's sha256.

From Python:

```python
from llmeval import load_dataset, score_outputs

samples = load_dataset("data/samples/capitals.jsonl")
result = score_outputs(samples, {"cap-1": "Paris", "cap-2": "Tokyo", ...}, ["exact_match", "f1"],
                       model_name="external:my-agent")
```

`examples/score_agent_outputs.py` scores two simulated agents and compares them with a paired bootstrap CI, a sign-flip test and a gate check.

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
| `judge` | an LLM grades the output against a rubric, normalised to [0, 1] | a judge model; references or context if the rubric uses them |
| `faithfulness` | share of the answer's claims supported by the retrieved context | context; a judge model unless run with the offline parts |
| `context_recall` | share of the reference answer's claims the context supports | context, references |
| `context_precision` | average precision of the useful chunks in retrieval order | context, references |
| `answer_relevance` | similarity of the question to questions generated back from the answer | a judge model, an embedder |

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

**Scored in batches.** The runner gives each metric all successful predictions at once (`score_batch`), so embedding similarity makes one encoder call per run and LLM judges run their calls concurrently. Scores outside [0, 1], NaN or the wrong count raise `MetricError` naming the metric.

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
- `metadata`: an optional object of tags (topic, difficulty, source); its keys are merged into the sample's metadata
- any other field is kept in `metadata` too

Metadata is saved with every sample's result, so `llmeval report` can break scores down by it.

## LLM-as-judge

Two modes, both in `llmeval.judges`, both using any `ModelClient` as the judge, so the judge gets the same retries, cache and rate limits as the model under test.

**Pointwise** (`PointwiseJudge`): score one output against a rubric. It is a regular metric:

```yaml
metrics:
  - f1
  - name: judge
    as: correctness_judge
    params: {model: "openai:gpt-4o-mini", rubric: correctness, cache: .cache/judge.sqlite}
```

Built-in rubrics are `correctness` (reads the reference), `helpfulness`, and `faithfulness` (reads the retrieved context). A rubric can also be written inline in the config (`name`, `criterion`, `scale_min`, `scale_max`, and a description for every level). The rubric decides which sample fields the judge needs, and those are checked before any call like any other metric's. The raw score, the judge's reasoning and the number of repair prompts are saved per sample under `details` in `samples.jsonl`.

**Pairwise** (`PairwiseJudge`): which of two outputs is better.

```python
from llmeval.judges import PairwiseJudge, pair_runs, summarize

judge = PairwiseJudge("openai:gpt-4o-mini", rubric="helpfulness", order="both", cache=".cache/judge.sqlite")
results = judge.compare_batch(pair_runs(run_a.result, run_b.result))
print(summarize(results))  # wins, ties, win rate, consistency, first-position rate
```

`order="both"` judges every pair twice with the answers swapped. If the two verdicts disagree, the pair counts as a tie (the MT-Bench rule) and `consistent` is False. `summarize` reports `first_position_rate`, the share of non-tie verdicts that went to whichever answer was shown first; 0.5 means no position bias. `order="random"` uses one call per pair with a seeded coin flip per sample id, and `order="fixed"` exists for measuring bias on purpose.

**Getting valid JSON back.** Judges reply with `{"reasoning": ..., "score": ...}`, reasoning first so it's written before the verdict. `extract_json` accepts the usual deviations (code fences, a sentence before or after, trailing commas, curly quotes) without changing any value. If the reply still doesn't parse or doesn't fit the schema (score 9 on a 1 to 5 scale, `"winner": "both"`), the judge gets one repair prompt quoting its reply and the exact problem. After that it's a failure: the metric raises with the failing sample ids, or with `on_error: zero` scores them 0 and records the error.

**Agreement.** `cohen_kappa(a, b, weights=None | "linear" | "quadratic")` and `percent_agreement` for judge vs human or judge vs judge. Checked against `sklearn.metrics.cohen_kappa_score` on 8,976 random label pairs (max difference 4.4e-16).

**Checking the bias statistics.** `python scripts/simulate_position_bias.py` runs the real pairwise code against a simulated judge that picks the first-shown answer with probability `bias` and the better answer otherwise. With 500 pairs, the estimates land within sampling error of the closed-form values:

| planted bias | consistency (expected) | first-position rate (expected) | win rate of better answer (expected) |
|---|---|---|---|
| 0.0 | 1.000 (1.000) | 0.500 (0.500) | 1.000 (1.000) |
| 0.1 | 0.878 to 0.908 (0.900) | 0.546 to 0.561 (0.550) | 0.939 to 0.954 (0.950) |
| 0.3 | 0.680 to 0.722 (0.700) | 0.639 to 0.660 (0.650) | 0.840 to 0.861 (0.850) |
| 0.5 | 0.478 to 0.512 (0.500) | 0.744 to 0.761 (0.750) | 0.739 to 0.756 (0.750) |

Ranges are over seeds 0, 1, 2. This tests the harness, not a real model; real judge bias is experiment 1.

### Is a real judge biased? (AlpacaEval 2.0, 14,429 GPT-4 Turbo judgments)

`python scripts/judge_bias.py --download` recovers the display order of every AlpacaEval 2.0 judgment from the judge's stored log-probabilities (AlpacaEval randomizes the order but doesn't save it) and treats the coin flip as a randomized experiment. The coin turned out to be flipped once per instruction and reused for all 18 models, so the test re-randomizes and the bootstrap resamples whole instructions (805 units, not 14,429). Full write-up: [experiments/judge_bias](experiments/judge_bias/README.md).

| finding | estimate (95% CI) |
|---|---|
| position effect: model win rate when shown first minus when shown second, averaged over 18 models | **-23.2 points** [-26.1, -20.0], p = 0.0001 |
| per model | from -6.2 (llama-2-7b-chat, win rate 4.9%) to -40.5 (gpt-4o, 51.3%); all 18 significant after Holm |
| leaderboard change from re-balancing the order exactly 50/50 | at most 0.15 points, no pair reordered |
| length: win-rate change per doubling of model/reference length, model and instruction fixed effects | **+9.3 points** [+8.2, +10.3] |

The judge prefers the second answer, most strongly for the models closest to the reference. AlpacaEval's randomization is what keeps the leaderboard intact; a fixed order would move every model by about 23 points, and by different amounts. The length result is an association with controls, not an intervention: `notebooks/judge_bias_open_judge.ipynb` runs a padding intervention and human-agreement check with an open judge on Colab.

`order_effect(scores, shown_first, strata=..., clusters=...)` in `llmeval.judges` does this analysis for any judge data with a randomized order, and `fixed_effects_slope` in `llmeval.stats` the length regression.

## RAG evaluation

`llmeval.rag` scores retrieval-augmented answers at the level of individual claims, so a low score points at the sentence that caused it. Each metric is built from swappable parts, and every part has an LLM version and an offline one:

| part | LLM | offline (no model) |
|---|---|---|
| split text into claims | `LLMClaimExtractor`: atomic, self-contained claims | `SentenceClaimExtractor`: one claim per sentence or list item |
| check a claim against the context | `LLMClaimVerifier`: supported / contradicted / not_found, with an evidence quote | `LexicalClaimVerifier`: content-word coverage, plus number and negation checks |
| which chunks were useful | `LLMChunkRelevance` | `LexicalChunkRelevance` |

```yaml
metrics:
  - name: faithfulness
    params: {model: "openai:gpt-4o-mini", cache: .cache/judge.sqlite}
  - name: faithfulness
    as: faithfulness_lexical
    params: {extractor: sentence, verifier: lexical}   # free, deterministic baseline
  - name: context_recall
    params: {model: "openai:gpt-4o-mini", cache: .cache/judge.sqlite}
```

**Quotes are checked.** The LLM verifier has to quote the passage that supports or contradicts each claim, and the harness checks that the quote really appears in the context (ignoring case, punctuation and spacing, with `...` allowed between fragments). Supported claims whose quote can't be found are counted as `n_unverified_support` in the details; with `unquoted_support: reject` they are scored as not found.

**Per-claim details.** Each sample's details list every claim with its verdict, reasoning and evidence, plus the judge calls and tokens the sample cost (`judge_usage`). Claims are checked in batches of 10 per call by default, so a 5-sentence answer costs 2 calls (extract + verify).

**Edge cases are decided, not left to chance.** An answer with no claims ("I don't know") gets `no_claims_score` (1.0 by default: it asserts nothing unsupported) and is marked `no_claims`; answer relevance is where evasive answers lose points, since a noncommittal answer scores 0 there. Context recall reads the first reference only, to keep judge cost linear in the dataset.

`configs/rag_mock.yaml` runs the offline parts on a small hand-written fixture (`data/samples/rag_mini.jsonl`, synthetic answers, one failure mode per sample) and runs in CI. One sample shows why these metrics exist: the answer "Yes, the Great Wall is visible from the Moon" scores token F1 0.78 against the reference "No. The Great Wall is not visible..." and faithfulness 0.

### How good is the offline baseline? (RAGTruth)

`python scripts/ragtruth_lexical_baseline.py --download` runs the offline faithfulness check on the QA part of [RAGTruth](https://github.com/ParticleMedia/RAGTruth), where people marked the hallucinated spans in 5,934 answers from six LLMs. The coverage threshold is picked on the train split and reported on the 900-answer test split, with 95% bootstrap CIs over answers. Full write-up: [experiments/ragtruth_lexical_baseline](experiments/ragtruth_lexical_baseline/README.md).

| test split, threshold 0.40 | value | 95% CI |
|---|---|---|
| sentence precision (flagged sentences that people also flagged) | 0.140 | 0.113 to 0.168 |
| sentence recall | 0.766 | 0.701 to 0.823 |
| sentence F1 | 0.237 | 0.197 to 0.277 |
| answer-level AUROC (1 - faithfulness vs "has a hallucination") | 0.681 | 0.646 to 0.716 |
| answer-level AUROC of answer length alone (a trivial baseline) | 0.729 | 0.684 to 0.773 |

The lexical check catches three quarters of hallucinated sentences but raises about six false alarms for every real one, because it can't follow paraphrase. At the answer level it does not beat answer length, a baseline with no knowledge of the context at all. Averaged per model it does order the six models exactly as the human hallucination rates do, and not in order of answer length. So it is usable for ranking systems and as a baseline for the LLM verifier, not for flagging individual answers.

## Statistics

`llmeval.stats` needs only numpy, and every function takes plain arrays, so it works on scores from anywhere (the multi-agent and fine-tuning projects import it directly).

| function | what it's for |
|---|---|
| `bootstrap_ci(values, clusters=None, method="bca")` | CI for a mean. Vectorized. `clusters` resamples whole groups when rows aren't independent (several questions per document) |
| `bootstrap_stat(statistic, n_units)` | CI for any statistic (AUROC, precision). The statistic receives resampled unit indices, so several arrays stay aligned |
| `wilson_ci(successes, n)` | CI for a proportion; used automatically for 0/1 metrics |
| `paired_permutation_test(a, b)` | sign-flip test on per-sample differences; exact up to 16 non-zero differences, Monte Carlo above. For 0/1 scores it is the exact McNemar test |
| `paired_bootstrap_ci(a, b)` | CI for the mean difference, resampling pairs together |
| `holm_adjust(p_values)` | family-wise correction when several metrics are tested on the same two runs |
| `minimum_detectable_effect`, `required_sample_size`, `mde_table` | normal-approximation power analysis for paired comparisons |
| `resampled_power`, `resampled_power_curve`, `resampled_mde` | the same questions answered without the normal formula: draw many datasets of size n from a pilot's paired differences, run the sign-flip test on each, count rejections. `shift=0.0` gives the false positive rate on data shaped like yours. Discrete differences (at most 20 distinct values) are moved to a new mean by exponential tilting, which keeps ties as ties; continuous ones by shifting. `llmeval power A B --resample 1000` adds this column |
| `meta_correlation(metric, human, level, method, resample)` | how well a metric agrees with human ratings. Both are (systems, inputs) grids. `level="summary"` correlates per input across systems and averages, `"system"` correlates system means, `"global"` everything. Pearson, Spearman or Kendall tau-b. The bootstrap resamples systems, inputs or both (default) |
| `compare_correlations(metric_a, metric_b, human)` | is metric B closer to people than metric A? Paired permutation test that swaps the two metrics' standardised scores, plus a bootstrap CI for the difference on shared resamples |
| `diebold_mariano(loss_a, loss_b, horizon)` | equal-accuracy test for two forecasts with autocorrelated errors, with the Harvey-Leybourne-Newbold correction (used by the grid forecasting project) |

```python
from llmeval.stats import bootstrap_ci, paired_permutation_test

ci = bootstrap_ci(run_b_f1)                         # Interval(estimate, low, high, method, ...)
test = paired_permutation_test(run_a_f1, run_b_f1)  # SignificanceResult(statistic=mean(b - a), p_value, ...)
```

Why these choices:

- **Paired, not two independent CIs.** Two systems answer the same questions, and the questions vary in difficulty far more than the systems do. Testing per-sample differences removes that shared variance; checking whether two separate CIs overlap throws it away and misses real differences.
- **A permutation test, not a t-test.** Eval scores are bounded, discrete and often piled up at 0 and 1. The sign-flip test needs only that, under "no difference", each paired difference is as likely to be positive as negative.
- **BCa as the default bootstrap.** It corrects the percentile interval for bias and skew. On a skewed 1 to 5 judge score at n = 10 it covered 0.883 against 0.864 for percentile.
- **Wilson for 0/1 metrics.** A bootstrap of 10 correct answers out of 10 has nothing to resample and returns [1, 1].
- **Holm, not Bonferroni.** Same guarantee (family-wise error) with more power, and no independence assumption between metrics.
- **The scipy checks are in the tests, not the dependencies.** The t distribution (for Diebold-Mariano) is implemented with the incomplete beta continued fraction, and tests compare it, BCa, Wilson, the McNemar equivalence and the paired t equivalence against scipy.

### Are the intervals right? (calibration check)

`python scripts/check_stats_calibration.py` simulates 2,000 evals per setting where the true mean is known. Full write-up: [experiments/stats_calibration](experiments/stats_calibration/README.md). Simulated data, not model results:

| check | result |
|---|---|
| 95% CI coverage, n ≥ 100, four score distributions | 0.937 to 0.963 for BCa |
| 95% CI coverage, n = 10, 90% accuracy | 0.656 for BCa, percentile and normal; 0.937 for Wilson |
| permutation test false positive rate at alpha 0.05 (n = 20, 50, 200) | 0.011, 0.030, 0.035 |
| power at the reported MDE, target 0.80 (n = 30, 100, 500) | 0.659, 0.735, 0.780 |

The last row matters in practice: the MDE from the normal formula is optimistic for discrete scores, so treat it as a lower bound.

### How many samples does an eval need? (AlpacaEval 2.0, real judge scores)

`python scripts/sample_size_power.py --download` uses the published per-instruction scores of a GPT-4 Turbo judge on 805 AlpacaEval 2.0 instructions for 18 models (153 pairs, no model calls), resamples each pair's real paired differences and runs the sign-flip test. Full write-up: [experiments/sample_size_power](experiments/sample_size_power/README.md).

| n prompts | smallest gap detectable with 80% power, judge probability | same, hard A/B verdict |
|---|---|---|
| 50 | 15.5 points | 21.2 points |
| 100 | 11.0 | 14.0 |
| 200 | 7.8 | 9.6 |
| 805 | 3.9 | 4.7 |

Medians over the 153 pairs, resampled MDE in win-rate points. Other findings: the hard verdict needs 1.48 times as many prompts as the judge's probability for the same power; pairing cuts variance 1.79-fold against comparing two win rates; for the judge's probability the normal formula is accurate within 6% at n ≥ 100, while for hard verdicts at n = 50 it overstates power by 6 points on average. None of the 9 pairs less than 2 points apart was significant on all 805 prompts.

That last check is why `resampled_power` tilts discrete differences instead of shifting them: shifting turns ties into small non-zero differences, and on the hard verdicts it reported a false positive rate of 0.052 at n = 50 where the test really runs at 0.023.

### Do the metrics agree with people? (SummEval expert ratings)

`python scripts/summeval_correlation.py --download` scores the 1,600 SummEval summaries (16 systems x 100 CNN/DailyMail articles, expert ratings on four dimensions) with the harness's metrics, adds G-Eval's published GPT-4 judge outputs as the judge column (no model calls), and correlates each with the experts. Full write-up: [experiments/summeval_metric_correlation](experiments/summeval_metric_correlation/README.md).

Summary-level Kendall tau (per article, across systems), 95% CI resampling systems and articles:

| metric | coherence | consistency | fluency | relevance |
|---|---|---|---|---|
| best reference-overlap metric | 0.105 (ROUGE-L) | 0.141 (ROUGE-2) | 0.092 (ROUGE-1) | 0.192 (ROUGE-1) |
| offline faithfulness vs the source | 0.068 | 0.382 | 0.314 | 0.112 |
| control: share of bigrams copied from the source | 0.167 | 0.351 | 0.261 | 0.134 |
| GPT-4 judge, one sample | 0.425 | 0.426 | 0.484 | 0.425 |
| GPT-4 judge, mean of 20 (G-Eval) | 0.463 [0.322, 0.587] | 0.418 [0.308, 0.546] | 0.457 [0.287, 0.588] | 0.453 [0.363, 0.528] |

Findings: the judge beats the best overlap metric by 0.26 to 0.36 Kendall on coherence and relevance (Holm p = 0.006). No overlap metric's lead over plain summary length survives resampling the systems, and BLEU never beats length. The offline faithfulness check is statistically tied with GPT-4 on consistency, but it is also tied with the copy rate, so on SummEval it is measuring extractiveness. Twenty judge samples beat one by at most 0.038 Kendall. Holding the 16 systems fixed makes the intervals 2.9 times narrower (median), so many metric-vs-metric differences in the literature hold only for the systems that were tested.

## Regression gates

`llmeval gate BASELINE CANDIDATE --policy POLICY` passes or fails a candidate run (new prompt, model or code) against a saved baseline on the same samples. Exit code 0 means pass, 3 means the gate failed, and 1 or 2 mean something broke, so CI can tell "worse" from "misconfigured".

```yaml
# gates/arithmetic.yaml
alpha: 0.05
rule: no_significant_drop          # default rule for every metric below
metrics:
  exact_match: {margin: 0.0, min_value: 0.8}
  char_similarity: {rule: non_inferior, margin: 0.05}
require_same_dataset: true         # fail if the dataset file changed
require_all_samples: true          # fail if the candidate skipped baseline samples
max_new_errors: 0                  # fail on any new failed sample
```

Each metric gets one of two rules, because "did it get worse?" has two honest answers depending on who carries the burden of proof:

| rule | fails when | false alarms | what a small suite does |
|---|---|---|---|
| `no_significant_drop` | the data show a drop larger than `margin` (one-sided paired sign-flip test, Holm-adjusted across metrics) | at most alpha | passes almost everything; the output says which drop it could have caught |
| `non_inferior` | the data do not show the drop is smaller than `margin` (one-sided sign-flip test against -margin, no adjustment needed because every metric must pass) | at most alpha false passes | fails good changes; the output says which margin it could support |

`min_value` adds a floor on the candidate's mean. Run-level checks (dataset hash, missing samples, new errors, a gated metric missing from a run) fail the gate before any statistics. `gate_scores(baseline_scores, candidate_scores, policy)` runs the same checks on plain arrays, for projects that score their own outputs.

**In CI.** The `eval-gate` job in `.github/workflows/ci.yml` reruns `configs/arithmetic_sim.yaml` (200 synthetic arithmetic questions, a simulated model that gets about 9% wrong, no network) and gates it against the committed run in `baselines/arithmetic_sim`, writing the table to the job summary. A second step plants a regression (`--set model.kwargs.error_rate=0.15`, 7 more wrong answers) and requires exit code 3, so the job also fails if the gate ever stops being able to fail. The 8-sample capitals set could not have been used: even 4 of 8 answers going from right to wrong gives an exact one-sided p of 1/16 = 0.0625.

When scoring changes on purpose, refresh the baseline in the same PR:

```bash
llmeval run configs/arithmetic_sim.yaml --output-dir /tmp/new-baseline
rm -rf baselines/arithmetic_sim && cp -r /tmp/new-baseline/arithmetic-sim-*/ baselines/arithmetic_sim
```

### How often is the gate wrong? (simulation)

`python scripts/simulate_gate.py --trials 1000` runs the real gate on 1,000 simulated suites per cell (baseline accuracy 0.85, 10% of samples discordant). Full write-up: [experiments/gate_operating_characteristics](experiments/gate_operating_characteristics/README.md). Simulated data, not model results:

| | n = 50 | n = 200 | n = 1000 |
|---|---|---|---|
| `no_significant_drop` false-fail rate (no real drop) | 0.011 | 0.026 | 0.043 |
| `no_significant_drop` catches a 5-point drop | 0.120 | 0.687 | 1.000 |
| `non_inferior` (margin 0.03) passes an unchanged system | 0.143 | 0.392 | 0.896 |
| `non_inferior` false-pass rate (true drop = margin) | 0.054 | 0.051 | 0.043 |
| same, with the first version's bootstrap lower bound | 0.113 | 0.048 | 0.038 |

The last row is why `non_inferior` uses the sign-flip test: the bootstrap version passed a candidate that really was 3 points worse twice as often as promised when only a handful of samples differed.

## Reports

```bash
llmeval report runs/<run_id>                                   # writes runs/<run_id>/report.html
llmeval report runs/<run_id> --baseline baselines/arithmetic_sim --slice-by op regroup -o report.html
llmeval report runs/<run_id> --json -o report.json             # the same content as data
```

One self-contained HTML file (inline CSS and SVG, no network access) with:

- **Scores** with 95% CIs (Wilson for 0/1 metrics, BCa bootstrap otherwise) and a small interval plot per metric.
- **Against the baseline** (with `--baseline`): the paired comparison from `llmeval compare`, with delta CIs, win/loss/tie counts and Holm-adjusted p-values.
- **Slices**: per-level means and CIs for each metadata key. Keys are picked automatically (scalar values, 2 to 12 levels, not one level per sample) or named with `--slice-by`. Each level is tested against the rest of the run with a two-sample permutation test, and the p-values are Holm-adjusted across every slice test in the report. A report with 30 slices would otherwise show one or two "significant" slices by chance alone.
- **Lowest-scoring samples** per metric, as collapsible cards with input, output, references and whatever the metric explained: a judge's reasoning, the faithfulness claim table with verdicts and evidence quotes. When more samples tie at the cut-off than are shown, the report says how many.
- **Biggest drops against the baseline**, with the baseline's output next to the new one.
- **All samples** in a table with a text filter.

On the CI suite, the regroup slice (carry or borrow needed) scores 4.2 points below the rest on exact match. That looks like a finding, but the raw p is 0.33 and the simulated model picks its errors by hash, so it is noise; the report shows the difference and its test side by side for exactly this reason. CI builds the report for the gated run and keeps it as the `eval-report` artifact.

Model outputs and judge text are untrusted, so everything is escaped and the page carries a Content-Security-Policy with no network access and one inline script pinned by its sha256 hash. The same inputs give a byte-identical file. Building a report takes 0.4 s for 200 samples and 13 s for 5,000 samples with 16 slice tests (2 vCPUs); almost all of it is the 10,000 permutations per test.

## Design notes

The reasoning behind each choice, with the alternatives, is in [docs/DESIGN.md](docs/DESIGN.md). The short version:

- **Best-of-references scoring.** If a sample lists several valid answers, it gets the score of its best match, the same way the SQuAD evaluation script does it.
- **Errors count as zeros.** If a model call fails, the error is recorded on that sample and it scores 0. A failure should lower the average, not disappear from it.
- **Offline tests.** `MockClient` returns canned answers and the API clients are tested against `httpx.MockTransport`, so the whole suite runs without API keys or network access.
- **One error taxonomy.** Every backend maps its failures to `RetryableError` (429, 408, 5xx, timeouts, dropped connections) or a fatal `ModelError` (bad key, bad request, unparseable body). The retry loop only looks at that one flag.
- **Retries respect the server.** Delays use capped exponential backoff with full jitter, but never come back sooner than the server's `Retry-After`. If the server asks for more than `max_retry_after` (60 s by default, e.g. a daily quota), the call fails at once instead of hanging the run.
- **Threads, not asyncio, for concurrency.** Every backend is blocking (httpx's sync client, `transformers.generate`) and network waits release the GIL, so a thread pool gets the same overlap with no second async code path to maintain. Threads also work unchanged inside Jupyter and inside someone else's event loop, where `asyncio.run` fails. Results always come back in sample order, and on Ctrl-C calls that haven't started are cancelled while calls in flight finish.
- **Local models cap concurrency.** `ModelClient.max_concurrency` lets a backend say how many calls it can take. The Hugging Face client sets 1: one model on one device gains nothing from parallel calls, and they would only queue on its lock while inflating measured latency.
- **Raw HTTP instead of vendor SDKs.** One dependency (`httpx`), explicit control over what gets retried (SDKs have their own hidden retry loops that would stack with ours), and easy offline tests.
- **Mean sentence BLEU is not corpus BLEU.** The runner averages per-sample scores (that's what the bootstrap resamples), so `bleu` in a run is mean smoothed sentence BLEU. `corpus_bleu()` is there when you need the single corpus number for comparison with papers.
- **Judges are metrics, not a separate system.** A judge plugs into `run_eval`, configs, the run store and (later) the statistics exactly like F1 does. The only extra is `score_batch_with_details`, a hook any metric can use to save an explanation next to its score.
- **One repair, then fail.** A judge that can't produce valid JSON after being shown its own mistake usually can't apply the rubric either, so more retries mostly buy cost. Failures raise by default because a silently missing judge score would bias the average.
- **Swapping fixes attribution, not cost.** `order="both"` doubles judge calls, and a biased judge's real preferences get diluted into ties rather than flipped. The simulation shows a judge with 30% position bias rating the clearly better answer at 0.85 instead of 1.0. That's the honest outcome, and the consistency rate says how much to trust it.
- **RAG metrics are assembled from parts.** Faithfulness and context recall are the same computation (extract claims, verify against the context) applied to the answer or to the reference. Keeping extraction and verification as separate parts means the offline baseline, the LLM version and any future NLI model share one metric and one set of details, so their scores can be compared sample by sample.
- **No template engine for the report.** The HTML is built with f-strings and `html.escape`, about 350 lines. Jinja2 would be one more runtime dependency for every user of a library whose main job is scoring, and its autoescaping would still need the CSP as a second line of defence. The report model (`Report`, pydantic) is separate from the renderer, so a different front end can use `--json`.
- **Slice tests are against the rest, not between levels.** "Is this slice worse than everything else?" is one test per level; all pairs of levels grow quadratically and are harder to read. For a two-level key both directions are the same test, so it is run once and counted once in the Holm correction.
- **A gate has to be able to fail.** CI runs the gate twice: once for real, once on a planted regression that must exit 3. A gate that silently passes everything (wrong path, metric renamed, policy typo) looks exactly like a healthy one otherwise. Policy files are strict (unknown keys are errors) for the same reason.
- **The simulated model is deterministic and monotone.** `sim:arithmetic` decides which questions to get wrong from a hash of (seed, prompt), so raising `error_rate` only adds errors. "7 more wrong answers" is then exactly reproducible in CI, which no real model allows. Changing `seed` simulates churn between two systems of similar accuracy.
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
  runner.py       run_eval()/arun_eval(): concurrent predict, score, aggregate
  usage.py        Pricing, LatencySummary, RunStats: latency percentiles, tokens, cost
  config.py       RunConfig (YAML, validated), --set overrides, template checks, config hash
  manifest.py     RunManifest, git info, package versions, seeding, hashing
  experiment.py   run_from_config(), score_from_config(), plan_run() for dry runs, seeded subset selection
  outputs.py      score_outputs(), load_predictions(): score outputs made outside the harness
  store.py        save_run/load_run: one plain-text directory per run, written atomically
  index.py        RunIndex: SQLite index over saved runs, rebuildable from the directories
  compare.py      paired comparison of two runs (CIs, p-values, Holm), power analysis from pilot runs
  gate.py         GatePolicy, gate_runs/gate_scores: pass or fail a candidate run against a baseline
  cli.py          llmeval run | score | compare | gate | power | report | runs | metrics
  report/
    build.py      build_report(): Report model, CIs, slices with slice-vs-rest tests, worst samples, drops
    html.py       render_html(): one self-contained HTML file, escaped, CSP-pinned script
  stats/
    bootstrap.py  Interval, bootstrap_ci (vectorized, clustered), bootstrap_stat, BCa
    proportion.py wilson_ci
    paired.py     paired permutation test, paired bootstrap CI, Holm adjustment
    twosample.py  two-sample permutation test (slice vs rest), exact or Monte Carlo
    power.py      minimum detectable effect, required sample size, mde_table
    forecast.py   Diebold-Mariano test with the HLN correction
    regression.py fixed_effects_slope: OLS slope after absorbing fixed effects, cluster-robust SEs
    distributions.py  normal and Student t (cdf, quantile) without scipy
    summary.py    metric_intervals(run)
  metrics/
    base.py       Metric interface, MetricInput, Requirement, score and requirement checks
    registry.py   MetricRegistry, register_metric/get_metric, entry-point plugins
    text.py       exact match, token F1
    bleu.py       13a tokenizer, sentence and corpus BLEU
    rouge.py      ROUGE-N, ROUGE-L (LCS)
    embedding.py  Embedder protocol, hashing and sentence-transformers embedders
  judges/
    rubric.py     Rubric with anchored levels; correctness, helpfulness, faithfulness
    prompts.py    pointwise, pairwise and repair prompt templates
    parsing.py    extract_json (fences, prose, trailing commas), schema validation
    base.py       JudgeCaller: ask, validate, one repair prompt; resolve_judge_client
    pointwise.py  PointwiseJudge (a Metric) and PointwiseVerdict
    pairwise.py   PairwiseJudge, order swapping, summarize, pair_runs
    agreement.py  Cohen's kappa (unweighted, linear, quadratic), percent agreement
    bias.py       order_effect: position bias from randomized single-order judgments, clustered
  rag/
    text.py       sentence splitter, content tokens, number extraction, quote matching
    prompts.py    claim extraction, claim verification, chunk relevance, question generation
    components.py claim extractors, claim verifiers, chunk relevance (LLM and offline)
    metrics.py    faithfulness, context recall, context precision, answer relevance
  models/
    base.py       ModelClient interface, GenerationParams, Completion, MockClient, EchoClient
    errors.py     error taxonomy, HTTP status mapping, Retry-After parsing
    retry.py      RetryPolicy, RetryingClient
    ratelimit.py  RateLimit, TokenBucket, RateLimiter (RPM + TPM), RateLimitedClient
    cache.py      cache_key, DiskCache (SQLite), CachedClient
    simulated.py  ArithmeticClient: a deterministic model with a tunable error rate (gate tests, CI)
    openai_client.py, anthropic_client.py, hf_client.py
    factory.py    make_client("provider:model")
tests/
docs/             DESIGN.md (architecture and tradeoffs), API.md (public API reference)
examples/         runnable examples: scoring agent outputs, a custom metric with an HTML report
configs/          example run configs (mock, mock judge, offline RAG, simulated CI suite, external outputs, OpenAI, local Qwen)
gates/            regression gate policies
baselines/        committed baseline runs the CI gate compares against
experiments/      write-ups with results.json and the command that produced them
prompts/          prompt templates
scripts/          benchmarks, BLEU/ROUGE agreement check, position-bias simulation, RAGTruth baseline, SummEval correlation, stats calibration,
                  gate simulation, arithmetic dataset generator, AlpacaEval judge bias, open-judge bias run
notebooks/        Colab notebooks for the runs that need a GPU
data/samples/
requirements.lock pinned, hash-checked dependency versions
.github/workflows/ci.yml
```

## License

MIT, see [LICENSE](LICENSE).
