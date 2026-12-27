"""Runs a model over a dataset and scores every prediction.

Order of work:
1. Resolve metric names to Metric instances and check that every sample has
   the fields those metrics need. This happens before any model call, so a
   config mistake costs nothing.
2. Generate a prediction per sample (errors are captured per sample), with
   up to `concurrency` calls in flight.
3. Score per metric in one batch, so batched metrics (embeddings, judges)
   make one call per run instead of one per sample.

Concurrency uses a thread pool rather than asyncio. Every backend is
blocking (httpx's sync client, transformers' generate), network waits release
the GIL, and threads work the same inside a script, a Jupyter cell or another
program's event loop, where `asyncio.run` would fail. `arun_eval` is there
for async callers: it runs the whole evaluation in a worker thread so it
never blocks their loop.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import mean
from typing import Any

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
from .usage import Pricing, compute_stats

log = logging.getLogger(__name__)

DEFAULT_TEMPLATE = "{input}"
ProgressFn = Callable[[int, int], None]  # (done, total)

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
                          wait_s=getattr(e, "wait_s", 0.0), retries=getattr(e, "retries", 0),
                          error=f"{type(e).__name__}: {e}")
    return Prediction(
        sample_id=sample.id,
        output=completion.text,
        latency_s=time.perf_counter() - start,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cached=completion.cached,
        wait_s=completion.wait_s,
        retries=completion.retries,
    )


def effective_concurrency(model: ModelClient, requested: int, n_samples: int) -> int:
    """Workers to use: what was asked for, capped by the model's own limit and the sample count."""
    if isinstance(requested, bool) or not isinstance(requested, int) or requested < 1:
        raise ValueError(f"concurrency must be a positive integer, got {requested!r}")
    workers = min(requested, max(n_samples, 1))
    if model.max_concurrency is not None and workers > model.max_concurrency:
        log.info("%s allows %d concurrent calls; using that instead of %d",
                 model.name, model.max_concurrency, workers)
        workers = model.max_concurrency
    return workers


def generate(
    model: ModelClient,
    samples: Sequence[Sample],
    template: str = DEFAULT_TEMPLATE,
    params: GenerationParams | None = None,
    *,
    concurrency: int = 1,
    progress: ProgressFn | None = None,
) -> list[Prediction]:
    """One prediction per sample, in sample order whatever order the calls finish in.

    If something interrupts the run (Ctrl-C, or an exception from `progress`),
    calls not yet started are cancelled and calls in flight are allowed to
    finish before the exception propagates, so no worker is left running.
    """
    workers = effective_concurrency(model, concurrency, len(samples))
    total = len(samples)
    if workers == 1:
        out = []
        for i, s in enumerate(samples, 1):
            out.append(predict(model, s, template, params))
            if progress:
                progress(i, total)
        return out

    results: list[Prediction | None] = [None] * total
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="llmeval") as pool:
        futures = {pool.submit(predict, model, s, template, params): i for i, s in enumerate(samples)}
        try:
            for done, fut in enumerate(as_completed(futures), 1):
                results[futures[fut]] = fut.result()  # predict() never raises Exception
                if progress:
                    progress(done, total)
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    assert all(r is not None for r in results)
    return results  # type: ignore[return-value]


def score_predictions(
    metrics: Mapping[str, Metric], samples: Sequence[Sample], predictions: Sequence[Prediction]
) -> tuple[list[dict[str, float]], list[dict[str, dict[str, Any]]]]:
    """Score each prediction with each metric. Errored predictions score 0.

    Returns per-sample scores and per-sample details ({metric name: details}),
    where details only appear for metrics that returned some.
    """
    if len(samples) != len(predictions):
        raise ValueError(f"{len(samples)} samples but {len(predictions)} predictions")
    scores: list[dict[str, float]] = [{} for _ in samples]
    details: list[dict[str, dict[str, Any]]] = [{} for _ in samples]
    ok = [i for i, p in enumerate(predictions) if p.error is None]
    items = [
        MetricInput(sample_id=samples[i].id, input=samples[i].input, prediction=predictions[i].output,
                    references=tuple(samples[i].references), context=tuple(samples[i].context))
        for i in ok
    ]
    for name, metric in metrics.items():
        try:
            values, extra = metric.score_batch_with_details(items)
        except MetricError:
            raise
        except Exception as e:
            raise MetricError(f"metric {name!r} failed: {type(e).__name__}: {e}") from e
        if len(values) != len(items):
            raise MetricError(f"metric {name!r} returned {len(values)} scores for {len(items)} samples")
        if len(extra) != len(items):
            raise MetricError(f"metric {name!r} returned {len(extra)} details for {len(items)} samples")
        for i, value, info in zip(ok, values, extra, strict=True):
            scores[i][name] = check_score(name, samples[i].id, value)
            if info:
                details[i][name] = info
        for i, pred in enumerate(predictions):
            if pred.error is not None:
                # errored samples score 0 so they drag the average down instead of silently vanishing
                scores[i][name] = 0.0
    return scores, details


def run_eval(
    model: ModelClient,
    samples: Iterable[Sample],
    metrics: MetricsArg = ("exact_match", "f1"),
    template: str = DEFAULT_TEMPLATE,
    dataset_name: str = "dataset",
    params: GenerationParams | None = None,
    *,
    concurrency: int = 1,
    pricing: Pricing | None = None,
    progress: ProgressFn | None = None,
) -> RunResult:
    """Run `model` on every sample and score the outputs.

    `metrics` is a list of registry names and/or Metric instances, or a dict
    of result name -> Metric (or a plain `(prediction, references) -> float`).
    `concurrency` is the most model calls in flight at once. `pricing` adds
    dollar costs to `result.stats`.
    """
    params = params or GenerationParams()
    samples = list(samples)
    metric_objs = resolve_metrics(metrics)
    check_requirements(metric_objs, samples)
    workers = effective_concurrency(model, concurrency, len(samples))

    t0 = time.perf_counter()
    predictions = generate(model, samples, template, params, concurrency=workers, progress=progress)
    wall = time.perf_counter() - t0
    scores, details = score_predictions(metric_objs, samples, predictions)

    return assemble_result(
        model.name, dataset_name, samples, predictions, scores, details, metric_names=list(metric_objs),
        params=params, wall_time_s=wall, concurrency=workers, pricing=pricing,
    )


def assemble_result(
    model_name: str,
    dataset_name: str,
    samples: Sequence[Sample],
    predictions: Sequence[Prediction],
    scores: Sequence[dict[str, float]],
    details: Sequence[dict[str, dict[str, Any]]],
    *,
    metric_names: Sequence[str],
    params: GenerationParams | None = None,
    wall_time_s: float | None = None,
    concurrency: int = 1,
    pricing: Pricing | None = None,
) -> RunResult:
    """Put samples, predictions and their scores together into a RunResult.

    Shared by `run_eval` (predictions from a model client) and `score_outputs`
    (predictions made somewhere else), so both produce the same kind of run
    and everything downstream (store, compare, gate, report) works on either.
    `wall_time_s=None` means the generation time is unknown, and the run gets
    no operational stats.
    """
    results = [
        SampleResult(
            sample_id=s.id, input=s.input, output=p.output, references=s.references, scores=sc, details=dt,
            metadata=s.metadata,
            latency_s=p.latency_s, input_tokens=p.input_tokens, output_tokens=p.output_tokens,
            cached=p.cached, wait_s=p.wait_s, retries=p.retries, error=p.error,
        )
        for s, p, sc, dt in zip(samples, predictions, scores, details, strict=True)
    ]
    aggregates = {name: mean(r.scores[name] for r in results) if results else 0.0 for name in metric_names}
    stats = (None if wall_time_s is None else
             compute_stats(results, wall_time_s=wall_time_s, concurrency=concurrency, pricing=pricing))
    return RunResult(
        model_name=model_name,
        dataset_name=dataset_name,
        samples=results,
        aggregates=aggregates,
        n_errors=sum(1 for r in results if r.error),
        n_cached=sum(1 for r in results if r.cached),
        params=(params or GenerationParams()).model_dump(mode="json"),
        stats=stats,
    )


async def arun_eval(
    model: ModelClient,
    samples: Iterable[Sample],
    metrics: MetricsArg = ("exact_match", "f1"),
    template: str = DEFAULT_TEMPLATE,
    dataset_name: str = "dataset",
    params: GenerationParams | None = None,
    *,
    concurrency: int = 1,
    pricing: Pricing | None = None,
) -> RunResult:
    """`run_eval` for async code: the run happens in a worker thread so the event loop stays free.

    `progress` is left out because it would be called from worker threads,
    where touching the caller's event loop is unsafe.
    """
    samples = list(samples)  # consume a generator here, not in another thread
    return await asyncio.to_thread(
        run_eval, model, samples, metrics, template, dataset_name, params,
        concurrency=concurrency, pricing=pricing,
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
