"""Runs a model over a dataset and scores every prediction."""

from __future__ import annotations

import time
from collections.abc import Iterable
from statistics import mean

from .metrics import METRICS, MetricFn
from .models import GenerationParams, ModelClient
from .types import Prediction, RunResult, Sample, SampleResult

DEFAULT_TEMPLATE = "{input}"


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


def run_eval(
    model: ModelClient,
    samples: Iterable[Sample],
    metrics: list[str] | dict[str, MetricFn] = ("exact_match", "f1"),
    template: str = DEFAULT_TEMPLATE,
    dataset_name: str = "dataset",
    params: GenerationParams | None = None,
) -> RunResult:
    params = params or GenerationParams()
    metric_fns = _resolve_metrics(metrics)
    results: list[SampleResult] = []
    for sample in samples:
        pred = predict(model, sample, template, params)
        if pred.error:
            # errored samples score 0 so they drag the average down instead of silently vanishing
            scores = {name: 0.0 for name in metric_fns}
        else:
            scores = {name: fn(pred.output, sample.references) for name, fn in metric_fns.items()}
        results.append(SampleResult(
            sample_id=sample.id, input=sample.input, output=pred.output,
            references=sample.references, scores=scores,
            latency_s=pred.latency_s, input_tokens=pred.input_tokens,
            output_tokens=pred.output_tokens, cached=pred.cached, error=pred.error,
        ))

    aggregates = {name: mean(r.scores[name] for r in results) if results else 0.0 for name in metric_fns}
    return RunResult(
        model_name=model.name,
        dataset_name=dataset_name,
        samples=results,
        aggregates=aggregates,
        n_errors=sum(1 for r in results if r.error),
        n_cached=sum(1 for r in results if r.cached),
        params=params.model_dump(mode="json"),
    )


def _resolve_metrics(metrics: list[str] | tuple[str, ...] | dict[str, MetricFn]) -> dict[str, MetricFn]:
    if isinstance(metrics, dict):
        return metrics
    unknown = [m for m in metrics if m not in METRICS]
    if unknown:
        raise KeyError(f"unknown metrics: {unknown}. available: {sorted(METRICS)}")
    return {m: METRICS[m] for m in metrics}
