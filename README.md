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
| Real API clients (OpenAI, Anthropic, HF) | day 2 |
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
- **Offline tests.** `MockClient` returns canned answers, so the whole test suite runs without API keys or network access.

## Project layout

```
src/llmeval/
  types.py        pydantic models: Sample, Prediction, SampleResult, RunResult
  datasets.py     JSONL/CSV loaders
  runner.py       run_eval(): predict, score, aggregate
  metrics/        exact match, token F1 (more coming)
  models/         ModelClient interface, MockClient, EchoClient
tests/
data/samples/
```

## License

MIT
