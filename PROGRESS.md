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
