# API reference

This is the public Python API of `llmeval` 0.1. Everything here is exported from a package `__init__` and covered by `tests/test_public_api.py`, which fails if a name that downstream projects use is renamed or removed. Anything not listed (modules starting with `_`, helpers inside modules) can change without notice.

Install: `pip install -e ".[dev]"` from a clone, or `pip install "llmeval @ git+https://github.com/Mayur074/llm-eval-harness"` from another project. Core dependencies are pydantic, httpx, numpy and PyYAML. Extras: `hf` (transformers, torch), `embeddings` (sentence-transformers).

Every function below has a docstring with the details; `help(llmeval.score_outputs)` shows it.

## Contents

1. [Data types](#data-types)
2. [Running and scoring](#running-and-scoring)
3. [Configs, runs on disk, comparison](#configs-runs-on-disk-comparison)
4. [Regression gates](#regression-gates)
5. [Model clients](#model-clients-llmevalmodels)
6. [Metrics](#metrics-llmevalmetrics)
7. [LLM judges](#llm-judges-llmevaljudges)
8. [RAG metrics](#rag-metrics-llmevalrag)
9. [Statistics](#statistics-llmevalstats)
10. [Reports](#reports-llmevalreport)
11. [Errors](#errors)
12. [Stability policy](#stability-policy)

## Data types

All are pydantic models, so `.model_dump()` and `.model_dump_json()` work on every one of them.

| type | fields that matter |
|---|---|
| `Sample` | `id`, `input`, `references: list[str]`, `context: list[str]` (retrieved passages), `metadata: dict` (used for report slices) |
| `Prediction` | `sample_id`, `output`, `error` (a failed sample scores 0), `latency_s`, `input_tokens`, `output_tokens`, `cached`, `wait_s`, `retries` |
| `SampleResult` | a sample's input, output, references and metadata, plus `scores: {metric: float}`, `details: {metric: dict}` (judge reasoning, claim tables), timing and `error` |
| `RunResult` | `model_name`, `dataset_name`, `samples: list[SampleResult]`, `aggregates: {metric: mean}`, `n_errors`, `n_cached`, `params`, `stats: RunStats or None` |
| `RunStats` | wall time, throughput, latency percentiles (`service` excludes our own waiting, `end_to_end` includes it), tokens, cost |
| `RunRecord` | `config: RunConfig`, `manifest: RunManifest`, `result: RunResult`. What `save_run` writes and `load_run` returns |
| `Pricing` | `input_per_mtok`, `output_per_mtok` in USD. There is no built-in price table |

Every score is a float in [0, 1], higher is better. The runner checks this and raises `MetricError` for NaN or out-of-range values.

## Running and scoring

```python
run_eval(model, samples, metrics=("exact_match", "f1"), template="{input}", dataset_name="dataset",
         params=None, *, concurrency=1, pricing=None, progress=None) -> RunResult
await arun_eval(...)                     # same arguments, runs in a worker thread, for async callers
```

Calls `model` once per sample (up to `concurrency` calls in flight; results come back in sample order), then scores each metric over the whole batch. `metrics` is a list of registry names and/or `Metric` instances, or a dict of result name to `Metric` or a plain `(prediction, references) -> float`. Requirements (references, context) are checked before the first model call. A failed call is recorded on the sample and scores 0 on every metric.

```python
score_outputs(samples, predictions, metrics=("exact_match", "f1"), *, model_name="external",
              dataset_name="dataset", on_missing="error", known_ids=None, params=None,
              wall_time_s=None, pricing=None) -> RunResult
load_predictions(path) -> list[Prediction]
```

For outputs made somewhere else: an agent, a model run on a Colab GPU, another team's system. `predictions` is a list of `Prediction` or a plain `{sample_id: output}` dict. The result is the same `RunResult` that `run_eval` returns, so everything below works on it.

- A sample with no prediction raises `PredictionsError`, or with `on_missing="zero"` scores 0 as a failure. Skipping hard samples can't raise a score.
- A prediction whose id is not in the dataset raises. Pass `known_ids` (all dataset ids) when `samples` is a subset.
- Duplicate ids raise.
- Latency and token stats are filled in when the predictions carry them. Throughput stays 0 unless `wall_time_s` is given, rather than being made up.

The predictions file format (`load_predictions`, `llmeval score`):

```json
{"id": "q1", "output": "Paris", "latency_s": 2.1, "input_tokens": 812, "output_tokens": 40}
{"id": "q2", "output": "", "error": "BudgetExceeded: stopped after 8 tool calls"}
```

`sample_id` is accepted for `id`, and `prediction` or `response` for `output`.

Example, scoring an agent and comparing it with a baseline (full version in `examples/score_agent_outputs.py`):

```python
from llmeval import load_dataset, score_outputs
from llmeval.stats import paired_bootstrap_ci, paired_permutation_test

samples = load_dataset("data/samples/arithmetic_200.jsonl")
a = score_outputs(samples, baseline_outputs, ["exact_match"], model_name="external:single-agent")
b = score_outputs(samples, new_outputs, ["exact_match"], model_name="external:agent-critic")
sa = [s.scores["exact_match"] for s in a.samples]
sb = [s.scores["exact_match"] for s in b.samples]
print(paired_bootstrap_ci(sa, sb), paired_permutation_test(sa, sb).p_value)
```

## Configs, runs on disk, comparison

```python
load_config(path, overrides=()) -> RunConfig          # overrides like ["dataset.limit=50", "params.temperature=0"]
run_from_config(config, *, client=None, command=None, repo_dir=None, progress=None) -> RunRecord
score_from_config(config, predictions_path, *, on_missing="error", command=None, repo_dir=None) -> RunRecord
save_run(record, output_dir=None, *, index=True) -> Path
load_run(run_dir) -> RunRecord
compare_runs(a, b, *, confidence=0.95, n_resamples=2000, n_permutations=10_000, seed=0) -> Comparison
```

`RunConfig` is strict (`extra="forbid"`): a misspelled key is an error with its location, and keys that look like credentials (`api_key`, `token`, ...) are refused, so configs can be committed. Paths inside a config are relative to the config file.

`score_from_config` applies the config's dataset selection and metrics to a predictions file and records the file's sha256 in `manifest.predictions`. The config's `model.spec` names the system; use `external:<name>` for something with no client, or a real spec (`hf:Qwen/Qwen2.5-0.5B-Instruct`) when the model ran on another machine.

`compare_runs` pairs the two runs on shared sample ids and returns, per metric, the mean difference with a paired bootstrap CI, a sign-flip permutation p-value and a Holm-adjusted p-value across metrics, plus warnings when the runs are not like for like (different dataset hash, different config beyond the model, dirty git tree).

## Regression gates

```python
load_policy(path) -> GatePolicy
gate_runs(baseline: RunRecord, candidate: RunRecord, policy) -> GateResult
gate_scores(baseline: dict[str, list[float]], candidate: dict[str, list[float]], policy,
            *, candidate_aggregates=None) -> list[MetricCheck]
```

Two rules per metric. `no_significant_drop` fails when the data show a drop larger than `margin` (one-sided paired sign-flip test, Holm across metrics). `non_inferior` passes only when the data show the drop is smaller than `margin`. `min_value` adds a floor. `gate_runs` also fails on run-level problems before any statistics: changed dataset, missing samples, more errors than `max_new_errors`. `gate_scores` is the statistical core on plain arrays, for projects that don't save runs. Every check reports the smallest drop it could have detected with 80% power.

```yaml
alpha: 0.05
rule: no_significant_drop
metrics:
  exact_match: {margin: 0.0, min_value: 0.8}
  char_similarity: {rule: non_inferior, margin: 0.05}
require_same_dataset: true
max_new_errors: 0
```

## Model clients (`llmeval.models`)

```python
make_client(spec, *, cache_path=None, retry=RetryPolicy(), cache_sampled=False, rate_limit=None, **kwargs) -> ModelClient
```

Specs: `openai:<model>`, `openai-compat:<model>` (needs `base_url=`, for vLLM, Ollama, llama.cpp), `anthropic:<model>`, `hf:<hub id>` (local, `[hf]` extra), `mock:<name>` (canned `answers=`), `echo`, `sim:arithmetic` (deterministic simulated model with a tunable `error_rate`), `external:<name>` (no client; outputs are scored with `score_outputs`). API keys come only from `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`.

Wrappers stack as `CachedClient(RetryingClient(RateLimitedClient(backend)))`: a cache hit never reaches the retry loop or the network, and every real attempt, retries included, waits for the rate limiter.

To add a backend, subclass `ModelClient` and implement `complete(prompt, params) -> Completion`. Raise `RetryableError` for transient failures and `ModelError` for permanent ones; the retry wrapper looks only at that distinction. Set `max_concurrency` if the backend can't take parallel calls.

Other names: `GenerationParams` (frozen: temperature, max_tokens, top_p, stop, seed), `Completion`, `MockClient`, `EchoClient`, `ArithmeticClient`, `RetryPolicy`, `RateLimit`, `RateLimiter`, `TokenBucket`, `DiskCache`, `cache_key`, `estimate_tokens`, `parse_spec`, and the error classes listed under [Errors](#errors).

## Metrics (`llmeval.metrics`)

Registered names: `exact_match`, `f1`, `bleu`, `rouge_1`, `rouge_2`, `rouge_l`, `embedding_similarity`, `judge`, `faithfulness`, `context_recall`, `context_precision`, `answer_relevance`. `llmeval metrics` lists them, plugins included.

```python
get_metric(name, **kwargs) -> Metric
register_metric(name, factory=None, *, overwrite=False)    # also works as a decorator
list_metrics() -> list[str]
```

A metric subclasses `Metric`, sets `name` and `requires` (a set of `Requirement.REFERENCES` / `Requirement.CONTEXT`), and implements `score(item: MetricInput) -> float`. Override `score_batch` when bulk scoring is cheaper (embeddings, judges), or `score_batch_with_details` to save an explanation next to each score. `FunctionMetric(name, fn)` wraps a plain function. Third-party packages can register metrics through the `llmeval.metrics` entry-point group. Example: `examples/custom_metric_and_report.py`.

Plain functions: `exact_match`, `token_f1`, `normalize` (SQuAD normalization), `em` and `f1` (best over references), `sentence_bleu`, `corpus_bleu`, `tokenize_13a`, `rouge_l`, `rouge_n`, `lcs_length`. BLEU matches sacrebleu and ROUGE matches rouge-score on 6,000 test pairs (`scripts/check_metric_agreement.py`).

Embeddings: `EmbeddingSimilarityMetric(embedder="st" | "hashing" | Embedder)`, `HashingEmbedder` (offline, character n-grams), `SentenceTransformerEmbedder`, `make_embedder`.

## LLM judges (`llmeval.judges`)

```python
PointwiseJudge(model, rubric="correctness", *, params=None, max_repairs=1, concurrency=4,
               on_error="raise", cache=None, **client_kwargs)            # a Metric, registered as "judge"
PairwiseJudge(model, rubric="helpfulness", *, order="both", seed=0, ...)
judge.compare(item: PairwiseItem) -> PairwiseResult
judge.compare_batch(items: list[PairwiseItem]) -> list[PairwiseResult]
summarize(results) -> PairwiseSummary                                     # win rate, ties, consistency, first-position rate
pair_runs(run_a, run_b, samples=None) -> list[PairwiseItem]
```

Rubrics: built-in `correctness` (reads the reference), `helpfulness`, `faithfulness` (reads the context), or your own `Rubric` with an anchor for every level. Replies are JSON with reasoning before the score; `extract_json` and `parse_reply` find and validate it, and `JudgeCaller` sends one repair prompt before giving up. `order="both"` judges every pair in both orders and calls an inconsistent pair a tie.

Agreement and bias: `cohen_kappa(a, b, weights=None | "linear" | "quadratic")`, `percent_agreement`, and `order_effect(scores, shown_first, strata=None, clusters=None)`, which estimates position bias from judge data where the order was randomized but each item was judged once, with a cluster randomization test and bootstrap CI.

## RAG metrics (`llmeval.rag`)

```python
FaithfulnessMetric(model=None, *, extractor="llm" | "sentence", verifier="llm" | "lexical", ...)
ContextRecallMetric(...)       # same computation on the reference answer
ContextPrecisionMetric(model=None, *, relevance="llm" | "lexical")
AnswerRelevanceMetric(model=None, *, n_questions=3, embedder="st")
```

Each metric is built from parts with one interface each (`ClaimExtractor`, `ClaimVerifier`, chunk relevance), and every LLM part has an offline twin, so `model=None` with the lexical parts runs in CI without a model. The LLM verifier must quote its evidence, and the quote is checked against the context (`quote_in_context`). Per-sample details hold the claim table with verdicts and evidence. Helpers: `split_sentences`, `average_precision`.

## Statistics (`llmeval.stats`)

Plain arrays in, pydantic results out. Only numpy is needed.

| function | use |
|---|---|
| `bootstrap_ci(values, *, clusters=None, method="bca")` | CI for a mean; `clusters` resamples whole groups |
| `bootstrap_stat(statistic, n_units)` | CI for any statistic of resampled unit indices (AUROC, precision) |
| `wilson_ci(successes, n)` | CI for a proportion; used automatically for 0/1 metrics |
| `paired_permutation_test(a, b, *, alternative)` | sign-flip test on per-sample differences; exact McNemar for 0/1 scores |
| `paired_bootstrap_ci(a, b)` | CI for the mean difference |
| `two_sample_permutation_test(x, y)` | unpaired, for slice vs rest |
| `holm_adjust(p_values)` | family-wise correction |
| `minimum_detectable_effect`, `required_sample_size`, `ci_halfwidth`, `mde_table` | normal-approximation power for paired designs |
| `resampled_power`, `resampled_power_curve`, `resampled_mde` | the same by resampling pilot differences; tilting keeps ties for discrete scores |
| `correlate`, `rankdata`, `level_correlation`, `meta_correlation`, `compare_correlations` | metric vs human agreement at summary, system or global level, with two-way bootstrap and a paired permutation test |
| `fixed_effects_slope(y, x, *, factors, clusters)` | OLS slope after absorbing fixed effects, cluster-robust SEs |
| `diebold_mariano(loss_a, loss_b, *, horizon)` | equal forecast accuracy, HLN correction (for the forecasting project) |
| `metric_intervals(run)` | a CI for every aggregate of a `RunResult` |

Result types: `Interval` (`estimate`, `low`, `high`, `confidence`, `method`), `SignificanceResult`, `PowerRow`, `ResampledPower`, `ResampledMDE`, `MetaCorrelation`, `CorrelationComparison`, `SlopeResult`.

## Reports (`llmeval.report`)

```python
build_report(record, *, baseline=None, slice_by=None, max_levels=12, worst_k=5, ...) -> Report
render_html(report) -> str
auto_slice_keys(record, max_levels=12) -> list[str]
```

`Report` is data (CIs, slices with slice-vs-rest tests, worst samples, biggest drops against the baseline); `render_html` turns it into one self-contained, escaped, CSP-locked HTML file.

## Errors

| error | raised when | CLI exit code |
|---|---|---|
| `RunConfigError`, `GatePolicyError`, `DatasetError`, `PredictionsError`, `MetricRequirementError`, `UnknownMetricError`, `models.ConfigError`, `ReportError` | something the user fixes in a config, dataset, policy or predictions file | 2 |
| `ModelError` and subclasses, `MetricError`, `RunStoreError` | a run or a saved run failed | 1 |
| (gate failed) | the candidate is worse by the policy | 3 |

`ModelError` subclasses: `RetryableError` (`RateLimitError`, `ServerError`, `ModelTimeoutError`, `ModelConnectionError`) and the fatal `AuthenticationError`, `BadRequestError`, `ResponseError`.

## Stability policy

From 0.1 on, the names in `tests/test_public_api.py::STABLE` keep their meaning and their required arguments. New optional keyword arguments and new names can be added. Saved runs stay loadable: new fields on stored models get defaults (`SampleResult.metadata`, `RunManifest.predictions` were added this way). A breaking change would bump the minor version while the major version is 0, and would be called out in PROGRESS.md.
