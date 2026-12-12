# Roadmap

Two-week plan for building `llmeval`, one milestone per day. Each day ends with working code, passing tests, and a note in [PROGRESS.md](PROGRESS.md).

| Day | Milestone |
|-----|-----------|
| 1 | Project scaffold, core data models (`Sample`, `Prediction`, `Result`), JSONL/CSV dataset loaders, text normalization, exact match + token F1, mock model client, minimal runner, tests |
| 2 | Real model clients (OpenAI, Anthropic, Hugging Face) behind one interface, with retries, timeouts and a response cache |
| 3 | More metrics: BLEU, ROUGE-L, embedding similarity, plus a metric registry so metrics can be picked by name |
| 4 | YAML run configs and a CLI (`llmeval run config.yaml`) |
| 5 | Results store (JSONL + SQLite), run metadata, token cost and latency tracking |
| 6 | LLM-as-judge with rubric prompts and structured (JSON) scores |
| 7 | Judge reliability: position-swap checks, judge vs human agreement (Cohen's kappa) |
| 8 | RAG evaluation: faithfulness, context relevance, answer relevance |
| 9 | Regression testing: compare two runs, bootstrap confidence intervals, paired significance test |
| 10 | Static HTML report with per-sample drill-down |
| 11 | Async execution with concurrency limits and rate limiting |
| 12 | Real benchmark run on a small public QA dataset, with real numbers in the README |
| 13 | CI integration: pytest plugin and a GitHub Actions eval gate that fails on regressions |
| 14 | Docs, examples, packaging and cleanup |

The harness is meant to be imported by the next two projects (`multi-agent-system` and `llm-finetuning-lab`) to score agents and fine-tuned models.
