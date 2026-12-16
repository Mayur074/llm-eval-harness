"""Runs a model over a dataset and scores every prediction.

Order of work:
1. Resolve metric names to Metric instances and check that every sample has
   the fields those metrics need. This happens before any model call, so a
   config mistake costs nothing.
2. Generate a prediction per sample (errors are captured per sample).
3. Score per metric in one batch, so batched metrics (embeddings, judges)
   make one call per run instead of one per sample.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from statistics import mean

from .metrics import (
    FunctionMetric,
    Metric,
    MetricError,
    MetricFn,
    MetricInput,
    check_requirements,
    check_score,
    get_metric,
)
from .models import GenerationParams, ModelClient
from .types import Prediction, RunResult, Sample, SampleResult

DEFAULT_TEMPLATE = "{input}"

MetricSpec = str | Metric
MetricsArg = Sequence[MetricSpec] | Mapping[str, Metric | MetricFn]


def predict(
    model: ModelClient,
    sample: Sample,
    template: str = DEFAULT_TEMPLATE,
    params: GenerationParams | None = None,
) -> Prediction:
    prompt = template.format(input=sample.input, context="\n\n".join(sample.context))
    start = time.perf_counter()
    try:
        completion = model.complete(prompt, params)
    except Exception as e:  # one bad sample shouldn't kill the whole run
        return Prediction(sample_id=sample.id, output="", latency_s=time.perf_counter() - start,
                          error=f"{type(e).__name__}: {e}")
    return Prediction(
        sample_id=sample.id,
        output=completion.text,
        latency_s=time.perf_counter() - start,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cached=completion.cached,
    )


def score_predictions(
    metrics: Mapping[str, Metric], samples: Sequence[Sample], predictions: Sequence[Prediction]
) -> list[dict[str, float]]:
    """Score each prediction with each metric. Errored predictions score 0."""
    if len(samples) != len(predictions):
        raise ValueError(f"{len(samples)} samples but {len(predictions)} predictions")
    scores: list[dict[str, float]] = [{} for _ in samples]
    ok = [i for i, p in enumerate(predictions) if p.error is None]
    items = [
        MetricInput(sample_id=samples[i].id, input=samples[i].input, prediction=predictions[i].output,
                    references=tuple(samples[i].references), context=tuple(samples[i].context))
        for i in ok
    ]
    for name, metric in metrics.items():
        try:
            values = metric.score_batch(items)
        except MetricError:
            raise
        except Exception as e:
            raise MetricError(f"metric {name!r} failed: {type(e).__name__}: {e}") from e
        if len(values) != len(items):
            raise MetricError(f"metric {name!r} returned {len(values)} scores for {len(items)} samples")
        for i, value in zip(ok, values, strict=True):
            scores[i][name] = check_score(name, samples[i].id, value)
        for i, pred in enumerate(predictions):
            if pred.error is not None:
                # errored samples score 0 so they drag the average down instead of silently vanishing
                scores[i][name] = 0.0
    return scores


def run_eval(
    model: ModelClient,
    samples: Iterable[Sample],
    metrics: MetricsArg = ("exact_match", "f1"),
    template: str = DEFAULT_TEMPLATE,
    dataset_name: str = "dataset",
    params: GenerationParams | None = None,
) -> RunResult:
    """Run `model` on every sample and score the outputs.

    `metrics` is a list of registry names and/or Metric instances, or a dict
    of result name -> Metric (or a plain `(prediction, references) -> float`).
    """
    params = params or GenerationParams()
    samples = list(samples)
    metric_objs = resolve_metrics(metrics)
    check_requirements(metric_objs, samples)

    predictions = [predict(model, s, template, params) for s in samples]
    scores = score_predictions(metric_objs, samples, predictions)

    results = [
        SampleResult(
            sample_id=s.id, input=s.input, output=p.output, references=s.references, scores=sc,
            latency_s=p.latency_s, input_tokens=p.input_tokens, output_tokens=p.output_tokens,
            cached=p.cached, error=p.error,
        )
        for s, p, sc in zip(samples, predictions, scores, strict=True)
    ]
    aggregates = {name: mean(r.scores[name] for r in results) if results else 0.0 for name in metric_objs}
    return RunResult(
        model_name=model.name,
        dataset_name=dataset_name,
        samples=results,
        aggregates=aggregates,
        n_errors=sum(1 for r in results if r.error),
        n_cached=sum(1 for r in results if r.cached),
        params=params.model_dump(mode="json"),
    )


def resolve_metrics(metrics: MetricsArg) -> dict[str, Metric]:
    """Turn the user's metrics argument into {result name: Metric}."""
    if isinstance(metrics, str):
        raise TypeError(f"metrics must be a list of names, not a single string; did you mean [{metrics!r}]?")
    resolved: dict[str, Metric] = {}
    if isinstance(metrics, Mapping):
        for name, m in metrics.items():
            if isinstance(m, Metric):
                resolved[name] = m
            elif callable(m):
                resolved[name] = FunctionMetric(name, m)
            else:
                raise TypeError(f"metric {name!r} must be a Metric or a callable, got {type(m).__name__}")
        return resolved
    for spec in metrics:
        metric = get_metric(spec) if isinstance(spec, str) else spec
        if not isinstance(metric, Metric):
            raise TypeError(f"expected a metric name or Metric instance, got {type(spec).__name__}")
        name = spec if isinstance(spec, str) else metric.name
        if name in resolved:
            raise ValueError(f"metric {name!r} requested twice; pass a dict to give each copy its own name")
        resolved[name] = metric
    return resolved
