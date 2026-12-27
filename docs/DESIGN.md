# Design

This document explains how `llmeval` is put together and why, including the options I rejected. The README says what the harness does; [API.md](API.md) lists the public functions; this file is about the tradeoffs.

## Goals and non-goals

**Goals**

1. **A number you can defend.** Every score comes with an interval, every comparison with a paired test, and every gate with the smallest regression it could have caught. An eval that can't say "this difference is noise" is worse than none, because it gets believed.
2. **Reproducible runs.** A run directory records the resolved config, the dataset's sha256, the exact sample ids, the seed, the git commit and package versions. Two runs that differ only in the model can be compared, and the tool warns when they differ in anything else.
3. **Cheap to run offline.** The whole test suite, the CI eval suite and the RAG metrics run with no API key and no network. Mock, echo and simulated clients exist for that, and every LLM part of a metric has a lexical twin.
4. **Small core.** Four runtime dependencies (pydantic, httpx, numpy, PyYAML). Statistics without scipy, HTML without Jinja2, HTTP without vendor SDKs.
5. **A library other projects import.** The multi-agent and fine-tuning projects use the same scoring, statistics and gates, so the public API is pinned by tests.

**Non-goals**

- A hosted dashboard or database. Runs are plain files; the SQLite index is derived and can be rebuilt.
- A benchmark collection. The harness loads JSONL/CSV; experiments download their public datasets with pinned hashes.
- Training or serving models.

## Architecture

```mermaid
flowchart LR
  subgraph inputs
    CFG[YAML config] --> RC[RunConfig]
    DS[JSONL / CSV] --> S[Sample list]
    PF[predictions JSONL] -.-> P
  end
  RC --> RUN[run_from_config]
  S --> RUN
  RUN --> GEN[generate: thread pool]
  GEN --> MC["Cached(Retrying(RateLimited(backend)))"]
  MC --> P[Prediction list]
  RC -.-> SC[score_from_config]
  PF -.-> SC
  SC --> P
  P --> SCORE[score_predictions: one batch per metric]
  SCORE --> M[metrics: lexical, embedding, judges, RAG]
  M -. judge calls .-> MC
  SCORE --> RR[RunResult + RunManifest = RunRecord]
  RR --> ST[(runs/id/ + index.sqlite)]
  ST --> CMP[compare_runs]
  ST --> GATE[gate_runs]
  ST --> REP[build_report -> render_html]
  CMP --> STATS[llmeval.stats]
  GATE --> STATS
  REP --> STATS
```

Layers, from the bottom:

| layer | modules | depends on |
|---|---|---|
| data types | `types.py`, `usage.py` | pydantic |
| statistics | `stats/` | numpy only, nothing else in the package |
| model clients | `models/` | httpx, types |
| metrics | `metrics/`, `judges/`, `rag/` | models (judges call models), types |
| execution | `runner.py`, `outputs.py` | metrics, models |
| reproducibility | `config.py`, `manifest.py`, `experiment.py`, `store.py`, `index.py` | execution |
| analysis | `compare.py`, `gate.py`, `report/` | stats, store |
| interface | `cli.py` | everything |

`stats` sits at the bottom with no imports from the rest of the package on purpose: the forecasting project imports `diebold_mariano` and the bootstrap without caring about LLMs.

## Data model

`Sample -> Prediction -> SampleResult -> RunResult`, plus `RunManifest` and `RunConfig` to make a `RunRecord`. All pydantic.

- **Pydantic over dataclasses.** Validation at the boundary (configs, datasets, judge replies, predictions files) is where most bugs come from, and pydantic gives typed errors with locations plus JSON round-tripping for the run store. The cost is a heavier dependency and some import time. Dataclasses plus hand-written validation would have been more code for worse error messages.
- **Per-sample scores are kept, not just means.** Every statistic downstream (paired tests, bootstrap, slices, gates) needs the per-sample vector. Saving only aggregates is the most common reason an eval result can't be re-analysed later.
- **Errors are samples, not exceptions.** A failed model call becomes a `Prediction` with `error` set and scores 0 on every metric. Dropping failures would make a flaky system look more accurate than it is. The same rule applies to missing predictions in `score_outputs`.
- **Scores are in [0, 1], higher is better.** Enforced by `check_score`. It lets gates and reports treat every metric the same way; a metric where lower is better is wrapped (`1 / (1 + error)` in the custom-metric example).

## Model clients

- **Raw HTTP instead of vendor SDKs.** The OpenAI and Anthropic SDKs each have their own retry loop, timeout policy and error classes. Stacking ours on top would retry retries. With httpx there is one error taxonomy (`RetryableError` vs fatal `ModelError`), one retry loop, and `httpx.MockTransport` makes the clients testable offline. The cost is keeping up with API changes by hand, which for two chat-completion endpoints is small.
- **Wrapper order is a correctness property.** `Cached(Retrying(RateLimited(backend)))`. Cache outermost, so a hit skips everything and a failure is never cached. Rate limiter innermost, so every attempt, including retries, is counted against the provider's limit. Tests pin each property.
- **Retries respect the server.** Capped exponential backoff with full jitter, never sooner than `Retry-After`, and immediate failure if the server asks for more than 60 s (a daily quota isn't worth waiting out mid-run).
- **Client-side rate limiting, not retries, handles 429s.** Measured on day 5: against a server allowing 20 requests/s with 32 workers, retries alone lost 55 to 63 of 200 samples, and the run looked faster because failed samples finished early. A token bucket at 95% of the limit gave 0 failures. The limiter reserves first and sleeps for the computed deficit, so requests are served in arrival order and a request larger than the bucket still finishes.
- **Sampled outputs aren't cached by default.** Caching a temperature 0.8 call freezes one random draw. Greedy and seeded calls are cached. The Anthropic client refuses `seed` instead of ignoring it, because an ignored seed would make the cache treat random output as reproducible.

## Execution

- **Threads, not asyncio.** Every backend is blocking (httpx's sync client, `transformers.generate`), and network waits release the GIL. A thread pool gets the same overlap with one code path, and works inside Jupyter and inside another program's event loop, where `asyncio.run` fails. `arun_eval` exists for async callers and runs the whole evaluation in a worker thread. The measured overhead is nil at this scale: model latency was flat from 1 to 64 workers, and 200 samples at 50 ms went from 11.3 s to 0.3 s.
- **Validate before spending money.** Metrics are resolved and every sample's required fields are checked before the first model call; `--dry-run` renders the first prompt without building a client.
- **Score per metric over the whole batch.** Embedding metrics encode each distinct string once per run, and judges run their own concurrency. A per-sample loop would make one embedding call per sample.
- **Generation and scoring are separable.** `run_eval` is `generate` + `score_predictions` + `assemble_result`, and `score_outputs` reuses the last two for outputs made elsewhere. This is what lets an agent framework or a Colab notebook produce outputs in its own way while llmeval only scores them. The alternative, a "replay" model client keyed by prompt, would have forced other systems to reproduce llmeval's exact prompt strings.

## Metrics

- **Registry with entry points.** Metrics are created by name so YAML configs can use them, and third-party packages register through the `llmeval.metrics` entry-point group, the mechanism pytest uses. Plugins load lazily and can't shadow a built-in.
- **BLEU and ROUGE written here, tested against the references.** Our BLEU matches sacrebleu to 1e-16 and ROUGE matches rouge-score exactly on 6,000 pairs. Writing them keeps two packages out of the runtime install and makes every rule readable. The cross-check makes them trustworthy. The runner reports mean sentence BLEU, which is not corpus BLEU; `corpus_bleu()` exists for comparisons with papers.
- **Judges are metrics.** `PointwiseJudge` is a `Metric`, so it goes through configs, the store, the report and the statistics like F1 does. The only addition is `score_batch_with_details`, which any metric can use to save an explanation.
- **One repair, then fail.** A judge that can't produce valid JSON after seeing its own mistake usually can't apply the rubric either. Failures raise by default because a silently missing judge score biases the mean.
- **Reasoning before the score** in the reply schema, so the judge commits to a justification before a number.
- **Swapping the order turns position bias into ties.** `order="both"` doubles cost and a biased judge's real preferences get diluted rather than flipped. The simulation shows a 30%-biased judge rating a clearly better answer at 0.85 instead of 1.0. That is the honest result; the consistency rate says how much to trust the win rate.
- **RAG metrics are assembled from parts.** Faithfulness and context recall are the same computation (extract claims, verify each against the context) on the answer or the reference. Separate extractor and verifier interfaces let the lexical baseline, the LLM verifier and a future NLI model share one metric and one details format, so their scores can be compared per sample. The LLM verifier must quote evidence, and the quote is checked against the context.

## Statistics

The design rule: report the uncertainty of the question being asked, and check every method by simulation before trusting it.

- **Wilson for 0/1 metrics, BCa bootstrap otherwise.** The day 8 calibration check found 65.6% coverage for a "95%" bootstrap CI at n = 10 and 90% accuracy, because 35% of such evals get everything right and every resample is identical. Wilson gave 93.7%. `metric_intervals` picks per metric.
- **Paired tests by default.** The same prompts go to both systems, so per-sample differences remove the between-prompt variance. On AlpacaEval the unpaired comparison had 1.79 times the variance (median over 153 pairs). The sign-flip permutation test is exact for small n, needs no normality, and for 0/1 scores is the exact McNemar test.
- **Bootstrap for intervals, permutation for p-values.** At tiny n the percentile bootstrap under-covers (the 8-sample demo shows a CI excluding 0 next to an exact p of 0.25), so decisions use the test and the CI is shown for size.
- **Clusters when rows aren't independent.** Several questions per document, or one random coin per instruction shared by 18 models. Experiment 1 found its first CI three times too narrow for this reason; `bootstrap_ci(clusters=...)` and `order_effect(clusters=...)` fix it.
- **Power from resampling, not only the formula.** The normal-approximation MDE is accurate for continuous scores but optimistic for hard verdicts at small n (formula power 6 points too high on average at n = 50). `resampled_power` runs the real test on datasets drawn from a pilot, and tilts discrete differences instead of shifting them, so ties stay ties.
- **No scipy at runtime.** The t distribution and incomplete beta (about 100 lines) and BCa are plain numpy and are tested against scipy, which is a dev dependency only. Keeping scipy out keeps the install small for projects that only need scoring.

## Regression gates

- **Two rules with different meanings.** `no_significant_drop` fails only when the data show a drop; with few samples it passes almost everything, which is why every check prints the drop it could detect. `non_inferior` passes only when the data rule a drop out; it is strict and expensive (an unchanged system passed 39% of the time at n = 200 with a 3-point margin). Which one fits depends on whether a false alarm or a missed regression costs more.
- **Multiplicity follows from what failing means.** "Fail if any metric dropped" is a union of tests and gets Holm. "Pass only if every metric is non-inferior" is an intersection-union test, already at level alpha.
- **The sign-flip test decides non-inferiority, not the bootstrap bound.** My first version used the bootstrap lower bound and the gate simulation showed an 11.3% false-pass rate at n = 50 instead of 5%.
- **A gate has to be able to fail.** CI runs the gate on a planted regression and requires exit code 3. A gate that silently passes everything (wrong path, renamed metric) looks exactly like a healthy one otherwise. Policies are strict YAML for the same reason.
- **A simulated model for CI.** `sim:arithmetic` chooses its errors from a hash of (seed, prompt), so raising the error rate only adds errors and a regression of exactly 7 answers is reproducible. No real model allows that.

## Reproducibility

- **Config hash covers what can change a score.** Model, metrics and their params, template, generation params, seed and dataset selection. It excludes the run name, output and cache locations, concurrency, rate limits and pricing, so the same eval run faster still hashes the same. The dataset path is excluded and its sha256 recorded instead: moving a file shouldn't change a run's identity; editing it should.
- **Run directories are written atomically** (temp directory, then rename), and the saved `run_id` always equals the directory name.
- **Experiments pin their data** by upstream commit and sha256, write `results.json`, and their write-ups copy numbers from it. Each states its hardware, versions, seed and runtime.
- **A hash-pinned lock file** (`requirements.lock`, from `uv pip compile --universal --generate-hashes`) is installed in a separate CI job, next to the matrix job that tests the newest allowed versions.

## Reports

- **Data, then rendering.** `build_report` returns a pydantic `Report`; `render_html` is about 350 lines of f-strings and `html.escape`. Jinja2 would add a dependency to every install and still need the CSP as a second defence.
- **Untrusted text.** Model outputs and judge rationales are escaped, and the page carries a Content-Security-Policy that allows no network access and one inline script pinned by hash.
- **Slice tests against the rest, Holm across the report.** A slice difference with no test next to it is how false findings start; the CI suite's "carry/borrow" slice is 4.2 points lower and p = 0.33.

## Alternatives considered

| decision | chosen | rejected | why |
|---|---|---|---|
| eval framework | build it | lm-evaluation-harness, OpenAI Evals, Ragas, DeepEval | those cover benchmarks or metric catalogues; none puts paired tests, power and gates at the centre, and the point of this project is that layer |
| config format | YAML + pydantic | TOML, Hydra/OmegaConf | nested lists of metric mappings read better in YAML; pydantic already validates; a 40-line override function covers `--set` |
| CLI | argparse | click, typer | eight commands don't justify a dependency |
| concurrency | threads | asyncio rewrite | blocking backends, works in notebooks and other event loops |
| run store | directories of JSON/JSONL + SQLite index | a database only | runs stay diffable and greppable; the index is a cache |
| HTTP | httpx | vendor SDKs | one retry loop, offline tests |
| stats | numpy | scipy, statsmodels | install size; every method is tested against scipy anyway |
| report | f-strings | Jinja2, a JS app | no dependency, one self-contained file that works as a CI artifact |

## Known limitations

- **No real model was called while building it.** The environment it was built in has no API keys and can't reach Hugging Face, so the API and local clients are tested against fakes and the experiments use published judge outputs. The open-judge part of experiment 1 and the neural metrics wait for a Colab run.
- **Text in, text out.** No multimodal samples, no multi-turn conversations as first-class samples (a conversation can be flattened into `input`).
- **One machine.** Concurrency is a thread pool in one process; very large evals would want a job queue.
- **Judges inherit their model's biases.** Experiment 1 measured a 23-point position effect in a GPT-4 Turbo judge. The harness can measure and mitigate this (randomized or swapped order), not remove it.
- **Lexical faithfulness is a baseline.** On RAGTruth it does not beat answer length at flagging single answers; on SummEval it mostly measures copying. It ranks systems; it does not detect individual hallucinations.
