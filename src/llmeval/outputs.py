"""Score outputs that were produced somewhere else.

`run_eval` calls a model itself. Often the outputs already exist: an agent
wrote its answers to a file, a fine-tuned model generated on a Colab GPU, or
another team sent a JSONL of responses. `score_outputs` scores those with the
same metrics and returns the same `RunResult`, so saving, comparing, gating
and reporting work unchanged.

Predictions file (JSONL), one object per line:

    {"id": "q1", "output": "Paris"}
    {"id": "q2", "output": "", "error": "TimeoutError: agent ran out of budget"}
    {"id": "q3", "output": "4", "latency_s": 2.1, "input_tokens": 812, "output_tokens": 40}

`id` (or `sample_id`) must match a dataset sample. `output` also accepts
`prediction` or `response`. `error`, `latency_s`, `input_tokens`,
`output_tokens` and `retries` are optional. A row with an `error` scores 0 on
every metric, the same rule `run_eval` applies to a failed model call.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from .metrics import check_requirements
from .models import GenerationParams
from .runner import MetricsArg, assemble_result, resolve_metrics, score_predictions
from .types import Prediction, RunResult, Sample
from .usage import Pricing

OnMissing = Literal["error", "zero"]
MISSING_ERROR = "MissingPrediction: no output for this sample in the predictions"

_ID_KEYS = ("id", "sample_id")
_OUTPUT_KEYS = ("output", "prediction", "response")
_OPTIONAL_KEYS = ("error", "latency_s", "input_tokens", "output_tokens", "retries")


class PredictionsError(ValueError):
    """A predictions file or mapping is malformed or doesn't match the dataset."""


def _first_key(row: dict[str, Any], keys: Sequence[str]) -> str | None:
    return next((k for k in keys if k in row), None)


def row_to_prediction(row: Any, where: str) -> Prediction:
    """Turn one predictions row into a Prediction. `where` names the row in error messages."""
    if not isinstance(row, dict):
        raise PredictionsError(f"{where}: expected a JSON object, got {type(row).__name__}")
    id_key = _first_key(row, _ID_KEYS)
    if id_key is None:
        raise PredictionsError(f"{where}: missing 'id' (or 'sample_id')")
    out_key = _first_key(row, _OUTPUT_KEYS)
    output = row.get(out_key) if out_key else None
    error = row.get("error")
    if output is None and error is None:
        raise PredictionsError(f"{where}: missing 'output' (or 'prediction'/'response'); "
                               "a sample that failed needs an 'error' instead")
    if output is not None and not isinstance(output, str):
        raise PredictionsError(f"{where}: 'output' must be a string, got {type(output).__name__}")
    extra = {k: row[k] for k in _OPTIONAL_KEYS if k in row and row[k] is not None}
    if error is not None:
        extra["error"] = str(error)
    try:
        return Prediction(sample_id=str(row[id_key]), output=output or "", **extra)
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors())
        raise PredictionsError(f"{where}: {problems}") from None


def load_predictions(path: str | Path) -> list[Prediction]:
    """Read a predictions JSONL file. Duplicate ids are an error, since it is unclear which one to score."""
    path = Path(path)
    if not path.is_file():
        raise PredictionsError(f"predictions file not found: {path}")
    predictions: list[Prediction] = []
    seen: dict[str, int] = {}
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            where = f"{path}:{lineno}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise PredictionsError(f"{where}: invalid JSON ({e.msg})") from None
            pred = row_to_prediction(row, where)
            if pred.sample_id in seen:
                first = seen[pred.sample_id]
                raise PredictionsError(f"{where}: duplicate id {pred.sample_id!r} (first on line {first})")
            seen[pred.sample_id] = lineno
            predictions.append(pred)
    if not predictions:
        raise PredictionsError(f"{path} has no predictions")
    return predictions


def align_predictions(
    samples: Sequence[Sample],
    predictions: Sequence[Prediction] | Mapping[str, str],
    *,
    on_missing: OnMissing = "error",
    known_ids: set[str] | None = None,
) -> list[Prediction]:
    """One prediction per sample, in sample order.

    `predictions` is a list of Prediction or a plain {sample id: output} dict.
    A sample with no prediction raises (`on_missing="error"`) or gets an
    errored prediction that scores 0 (`"zero"`), so a system that skipped
    hard questions can't look better than one that tried them.

    A prediction whose id is not in `known_ids` (default: the ids of
    `samples`) raises: it almost always means the predictions belong to a
    different dataset or the ids were rewritten. Pass the full dataset's ids
    as `known_ids` when `samples` is a subset, so predictions for samples
    outside the subset are ignored instead.
    """
    if on_missing not in ("error", "zero"):
        raise ValueError(f"on_missing must be 'error' or 'zero', got {on_missing!r}")
    if isinstance(predictions, Mapping):
        preds = [Prediction(sample_id=str(k), output=_as_output(k, v)) for k, v in predictions.items()]
    else:
        preds = list(predictions)
    by_id: dict[str, Prediction] = {}
    for p in preds:
        if not isinstance(p, Prediction):
            raise PredictionsError(f"expected Prediction objects, got {type(p).__name__}")
        if p.sample_id in by_id:
            raise PredictionsError(f"duplicate prediction for sample {p.sample_id!r}")
        by_id[p.sample_id] = p

    ids = [s.id for s in samples]
    if len(set(ids)) != len(ids):
        raise PredictionsError("dataset has duplicate sample ids, so predictions can't be matched to samples")
    known = known_ids if known_ids is not None else set(ids)
    unknown = [sid for sid in by_id if sid not in known]
    if unknown:
        raise PredictionsError(f"{len(unknown)} prediction(s) for ids not in the dataset, e.g. {unknown[:3]}")
    missing = [sid for sid in ids if sid not in by_id]
    if missing and on_missing == "error":
        raise PredictionsError(f"{len(missing)} of {len(ids)} samples have no prediction, e.g. {missing[:3]}; "
                               "pass on_missing='zero' (CLI: --missing zero) to score them as failures")
    return [by_id.get(sid) or Prediction(sample_id=sid, output="", error=MISSING_ERROR) for sid in ids]


def _as_output(key: Any, value: Any) -> str:
    if not isinstance(value, str):
        raise PredictionsError(f"output for {key!r} must be a string, got {type(value).__name__}")
    return value


def _has_usage(predictions: Sequence[Prediction]) -> bool:
    return any(p.latency_s or p.input_tokens or p.output_tokens for p in predictions)


def score_outputs(
    samples: Sequence[Sample],
    predictions: Sequence[Prediction] | Mapping[str, str],
    metrics: MetricsArg = ("exact_match", "f1"),
    *,
    model_name: str = "external",
    dataset_name: str = "dataset",
    on_missing: OnMissing = "error",
    known_ids: set[str] | None = None,
    params: GenerationParams | None = None,
    wall_time_s: float | None = None,
    pricing: Pricing | None = None,
) -> RunResult:
    """Score outputs made elsewhere, as if `run_eval` had produced them.

    Operational stats (latency percentiles, tokens, cost) are filled in when
    the predictions carry latency or token counts. Throughput needs the wall
    time of the original run, so it is 0 unless `wall_time_s` is given.
    `params` records how the outputs were generated, if known.
    """
    samples = list(samples)
    metric_objs = resolve_metrics(metrics)
    check_requirements(metric_objs, samples)
    aligned = align_predictions(samples, predictions, on_missing=on_missing, known_ids=known_ids)
    scores, details = score_predictions(metric_objs, samples, aligned)
    with_stats = wall_time_s is not None or pricing is not None or _has_usage(aligned)
    return assemble_result(
        model_name, dataset_name, samples, aligned, scores, details, metric_names=list(metric_objs),
        params=params, wall_time_s=(wall_time_s or 0.0) if with_stats else None, pricing=pricing,
    )
