# Roadmap

A two-week plan for `llmeval`. The goal isn't just another metrics wrapper. Each part comes with a small experiment and a written finding, so the repo shows both working software and sound evaluation methodology.

Every day ends with working code, passing tests, and a note in [PROGRESS.md](PROGRESS.md). Experiments are written up in `experiments/` with the exact command to reproduce them.

## Engineering track

| Day | Milestone |
|-----|-----------|
| 1 | Scaffold, typed data models, JSONL/CSV loaders, exact match + token F1, mock client, runner, tests |
| 2 | Model clients (OpenAI, Anthropic, local Hugging Face) behind one interface: retries with exponential backoff, timeouts, a disk cache keyed on (model, prompt, params) so reruns are free and deterministic. CI (ruff + pytest) pulled forward to today. **Done 2026-12-15** |
| 3 | Metric registry plus BLEU, ROUGE-L and embedding similarity. Metrics declare what they need (references, context, a judge model) so the runner can validate a config before spending money. **Done 2026-12-16** |
| 4 | YAML run configs validated with pydantic, a CLI (`llmeval run`, `llmeval compare`), seeds and run manifests (git SHA, config hash, package versions) for reproducibility, plus a pinned lock file (`requirements.lock`) for exact installs **Done 2026-12-17** |
| 5 | Concurrent execution with a concurrency limit (a thread pool, see DESIGN notes in the README for why not asyncio, plus `arun_eval` for async callers) and token-bucket rate limiting on RPM and TPM; a results store (run directories + SQLite index); token cost and p50/p95 latency tracking **Done 2026-12-18** |
| 6 | LLM-as-judge: rubric prompts, structured JSON output with schema validation and repair, pointwise and pairwise modes, order swapping with position-bias stats, Cohen's kappa **Done 2026-12-19** |
| 7 | RAG evaluation: claim-level faithfulness (split the answer into claims, check each against the context), context precision/recall, answer relevance. Added: offline lexical parts for every LLM part, evidence-quote checking, and a measured baseline on RAGTruth **Done 2026-12-20** |
| 8 | Statistics: bootstrap confidence intervals, a paired permutation test for A vs B, minimum detectable effect for a given dataset size. Added: Wilson intervals for 0/1 metrics, clustered bootstrap, Holm correction, Diebold-Mariano for the forecasting project, and a simulation check of coverage, test size and power **Done 2026-12-21** |
| 9 | Regression gates: compare a run to a baseline and fail when a metric drops beyond its CI; GitHub Actions workflow running a small eval suite on every PR. Built as two explicit rules (`no_significant_drop` and `non_inferior`) with a power report, a 200-sample simulated suite (the 8-sample capitals set can't detect even a drop from 50% to 0%), a planted-regression self-test in CI, and a simulation of both rules' error rates **Done 2026-12-22** |
| 10 | Static HTML report: aggregate table with CIs, per-slice breakdowns (by metadata tag), worst-sample drill-down, judge rationales. Added: slice-vs-rest permutation tests with Holm correction, a baseline diff with the biggest per-sample drops, a CSP-locked self-contained file, and the report as a CI artifact **Done 2026-12-23** |
| 11 to 13 | Experiments (below). Day 11 (2026-12-24): resampled power and MDE in `llmeval.stats`, and experiment 3 on real AlpacaEval 2.0 judge scores (18 models, 153 pairs) **Done 2026-12-24**. Day 12 (2026-12-25): `llmeval.stats.correlation` (meta-evaluation statistics) and experiment 2 on SummEval **Done 2026-12-25**. Day 13 (2026-12-26): `order_effect`, `fixed_effects_slope` and experiment 1 on 14,429 real GPT-4 Turbo judgments; the open-judge run is a Colab notebook **Done 2026-12-26** |
| 14 | Design doc (`docs/DESIGN.md`), API docs, examples, packaging, cleanup, README results section. Added: `score_outputs` / `llmeval score` for outputs made outside the harness (what the agent and fine-tuning projects need), public API tests, a wheel check in CI **Done 2026-12-27** |

**Calendar from here** (day 6 landed two days late, and the project ends 2026-12-27): day 8 on Dec 21, day 9 on Dec 22, day 10 on Dec 23, experiments on Dec 24 to 26, day 14 on Dec 27. To fit, the experiments run on public datasets with human labels that can be downloaded from GitHub, and the judge-model runs go to a Colab notebook if no API key is available. Order after day 11: experiment 2 on Dec 25 (SummEval expert ratings, from the G-Eval repository on GitHub, for the offline metrics), experiment 1 on Dec 26 (judge position and verbosity bias; the model runs go in a Colab notebook).

## Experiments track

Each one runs end to end with the harness and reports real numbers, not projections.

1. **Is the judge biased?** Measure position bias (does swapping A and B flip the verdict?) and verbosity bias (does a padded answer win more often?). Then check agreement with human preference labels from a public dataset, reported as Cohen's kappa. **Part 1 done 2026-12-26** on AlpacaEval 2.0: the display order of 14,429 GPT-4 Turbo judgments was recovered from the stored log-probabilities and analysed as a cluster-randomized experiment (position effect -23.2 points [-26.1, -20.0]; length association +9.3 points per doubling with model and instruction fixed effects), [write-up](experiments/judge_bias/README.md). Part 2 (open judge on MT-Bench human judgments: both orders, a padding intervention, kappa vs experts) is `notebooks/judge_bias_open_judge.ipynb`, waiting for a Colab run.
2. **Do the metrics agree with people?** Compute Spearman correlation between each metric (EM, F1, ROUGE-L, embedding similarity, judge score) and human ratings on a public dataset. Which cheap metric is a good enough proxy? For RAG: the offline faithfulness baseline is already measured on RAGTruth (day 7, [write-up](experiments/ragtruth_lexical_baseline/README.md)); the experiment adds the LLM verifier on the same test split, compared on the same answers. **Done 2026-12-25 for the offline metrics and a published GPT-4 judge** on SummEval (1,600 summaries, 4 expert dimensions), with summary- and system-level correlations, two-way bootstrap CIs, permutation tests between metrics, and length and copy-rate controls, [write-up](experiments/summeval_metric_correlation/README.md). Still open: neural metrics (sentence encoder, BERTScore) and a small open judge, which need Hugging Face downloads and go in the Colab notebook with experiment 1.
3. **How many samples do you need?** Use bootstrap analysis to show how CI width shrinks with dataset size, and how big a difference between two prompts you can actually detect with 50, 200 or 1000 samples. The day 8 calibration check found the normal-approximation MDE optimistic for 0/1 scores (power 0.74 instead of 0.80 at n = 100), so this experiment estimates power by resampling real paired differences instead of trusting the formula. Data: the published AlpacaEval 2.0 per-instruction judge scores (GPT-4 Turbo judge, 805 instructions, 18 models), downloadable from GitHub, so it needs no model calls. Also compares the judge's probability against its hard verdict, and paired against unpaired comparison. **Done 2026-12-24**, [write-up](experiments/sample_size_power/README.md)

Models: small open models that run on CPU or free Colab (for example Qwen2.5-0.5B/1.5B-Instruct), so anyone can reproduce the results without paid API keys. API backends are supported but optional.

## Still open after the two weeks

- Experiment 1, part 2: `notebooks/judge_bias_open_judge.ipynb` on a free Colab T4. The script is tested offline; no numbers until it runs.
- Neural metrics for experiment 2 (a sentence encoder, BERTScore, a small open judge on SummEval). Not written yet: they need Hugging Face downloads, so they belong in a Colab notebook.
- The LLM claim verifier on the RAGTruth test split, compared with the lexical baseline on the same answers (needs an API key or a Colab judge).
- Label-swapped judge prompts to separate position bias from a preference for the label token.

## Used by the next projects

`multi-agent-system` and `llm-finetuning-lab` will import this harness to score agents and fine-tuned models, so the public API (`run_eval`, `score_outputs`, metrics, judges, `compare`, gates, `llmeval.stats`) is treated as stable from day 4 on. `tests/test_public_api.py` pins the names they use, and [docs/API.md](docs/API.md) documents them.
