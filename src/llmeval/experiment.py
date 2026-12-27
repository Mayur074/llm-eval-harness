"""Run an evaluation from a RunConfig and record how it was produced.

    from llmeval.config import load_config
    from llmeval.experiment import run_from_config
    record = run_from_config(load_config("configs/capitals.yaml"))
    record.result.aggregates, record.manifest.run_id
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .config import RunConfig, RunConfigError
from .datasets import DatasetError, load_dataset
from .manifest import (
    DatasetInfo,
    PredictionsInfo,
    RunManifest,
    canonical_hash,
    file_sha256,
    git_info,
    make_run_id,
    seed_everything,
    utc_now,
)
from .metrics import Metric, check_requirements, get_metric
from .models import ModelClient, make_client
from .outputs import MISSING_ERROR, OnMissing, load_predictions, score_outputs
from .runner import ProgressFn, run_eval
from .types import RunResult, Sample

log = logging.getLogger(__name__)


class RunRecord(BaseModel):
    """A finished run: the config it came from, its manifest and its results."""

    config: RunConfig
    manifest: RunManifest
    result: RunResult


class RunPlan(BaseModel):
    """What a run would do, worked out without calling the model (`llmeval run --dry-run`)."""

    run_name: str
    model_spec: str
    dataset_path: str
    n_total: int
    n_selected: int
    metrics: list[str]
    config_hash: str
    first_prompt: str


def select_samples(samples: Sequence[Sample], limit: int | None, shuffle: bool, seed: int) -> list[Sample]:
    """Pick the samples to evaluate.

    Without `shuffle`, the first `limit` rows. With it, a random subset drawn
    with `random.Random(seed)`, returned in file order so outputs stay easy to
    read and diff. The same seed and file always give the same subset.
    """
    samples = list(samples)
    if limit is None or limit >= len(samples):
        return samples
    if not shuffle:
        return samples[:limit]
    keep = set(random.Random(seed).sample(range(len(samples)), limit))
    return [s for i, s in enumerate(samples) if i in keep]


def build_metrics(config: RunConfig) -> dict[str, Metric]:
    metrics: dict[str, Metric] = {}
    for m in config.metrics:
        try:
            metrics[m.result_name] = get_metric(m.name, **m.params)
        except (TypeError, ValueError) as e:  # wrong, missing or invalid params for that metric's constructor
            raise RunConfigError(f"metric {m.name!r}: bad params {_redact(m.params)}: {e}") from None
    return metrics


def _redact(params: dict[str, Any]) -> dict[str, Any]:
    """Shorten long param values (a judge's canned replies, inline rubrics) for error messages."""
    return {k: (v if len(repr(v)) <= 60 else f"<{type(v).__name__}, {len(repr(v))} chars>") for k, v in params.items()}


def build_client(config: RunConfig) -> ModelClient:
    m = config.model
    try:
        return make_client(m.spec, cache_path=m.cache, retry=m.retry, cache_sampled=m.cache_sampled,
                           rate_limit=m.rate_limit, **m.kwargs)
    except TypeError as e:  # unknown kwarg for that backend
        raise RunConfigError(f"model {m.spec!r}: bad kwargs {sorted(m.kwargs)}: {e}") from None


def _prepare(config: RunConfig) -> tuple[list[Sample], list[Sample], dict[str, Metric]]:
    all_samples = load_dataset(config.dataset.path)
    if not all_samples:
        raise DatasetError(f"dataset {config.dataset.path} has no samples")
    selected = select_samples(all_samples, config.dataset.limit, config.dataset.shuffle, config.seed)
    metrics = build_metrics(config)
    check_requirements(metrics, selected)
    return all_samples, selected, metrics


def _format_prompt(config: RunConfig, sample: Sample) -> str:
    return config.template.format(input=sample.input, context="\n\n".join(sample.context))


def plan_run(config: RunConfig) -> RunPlan:
    """Load data, build metrics and check requirements, but make no model calls."""
    all_samples, selected, metrics = _prepare(config)
    return RunPlan(
        run_name=config.name,
        model_spec=config.model.spec,
        dataset_path=str(config.dataset.path),
        n_total=len(all_samples),
        n_selected=len(selected),
        metrics=list(metrics),
        config_hash=config.config_hash(),
        first_prompt=_format_prompt(config, selected[0]),
    )


def run_from_config(
    config: RunConfig,
    *,
    client: ModelClient | None = None,
    command: list[str] | None = None,
    repo_dir: str | Path | None = None,
    progress: ProgressFn | None = None,
) -> RunRecord:
    """Run the evaluation described by `config`.

    `client` overrides the one built from `config.model` (tests use this to
    inject a fake). `repo_dir` is where to read git info from; defaults to
    the current directory.
    """
    all_samples, selected, metrics = _prepare(config)
    config_hash = config.config_hash()
    started_at = utc_now()
    t0 = time.perf_counter()

    own_client = client is None
    model = client if client is not None else build_client(config)
    # Seed after the client exists: building an HF client imports torch, which is then seeded too.
    seeded = seed_everything(config.seed)
    try:
        log.info("running %s: %d/%d samples, model %s", config.name, len(selected), len(all_samples), model.name)
        result = run_eval(
            model, selected, metrics=metrics, template=config.template,
            dataset_name=config.dataset.display_name, params=config.params,
            concurrency=config.concurrency, pricing=config.model.pricing, progress=progress,
        )
    finally:
        if own_client:
            model.close()

    manifest = _manifest(config, config_hash, model.name, all_samples, selected, seeded, started_at, t0,
                         command, repo_dir)
    return RunRecord(config=config, manifest=manifest, result=result)


def score_from_config(
    config: RunConfig,
    predictions_path: str | Path,
    *,
    on_missing: OnMissing = "error",
    command: list[str] | None = None,
    repo_dir: str | Path | None = None,
) -> RunRecord:
    """Score a predictions file against the dataset and metrics in `config` (`llmeval score`).

    No model is called, so `config.model.spec` only names the system that
    made the outputs: `external:<name>` for an agent or pipeline, or a real
    spec such as `hf:Qwen/Qwen2.5-0.5B-Instruct` when the model ran on another
    machine. The same dataset selection (`limit`, `shuffle`, `seed`) applies
    as in `llmeval run`; predictions for samples outside that selection are
    ignored, and predictions for ids not in the dataset at all are an error.
    The manifest records the predictions file's hash next to the dataset's.
    """
    all_samples, selected, metrics = _prepare(config)
    predictions_path = Path(predictions_path)
    predictions = load_predictions(predictions_path)
    config_hash = config.config_hash()
    started_at = utc_now()
    t0 = time.perf_counter()
    seeded = seed_everything(config.seed)
    result = score_outputs(
        selected, predictions, metrics, model_name=config.model.spec, dataset_name=config.dataset.display_name,
        on_missing=on_missing, known_ids={s.id for s in all_samples}, params=config.params,
        pricing=config.model.pricing,
    )
    manifest = _manifest(config, config_hash, config.model.spec, all_samples, selected, seeded, started_at, t0,
                         command, repo_dir)
    manifest.predictions = PredictionsInfo(
        path=str(predictions_path.resolve()),
        sha256=file_sha256(predictions_path),
        n_rows=len(predictions),
        n_missing=sum(1 for s in result.samples if s.error == MISSING_ERROR),
    )
    return RunRecord(config=config, manifest=manifest, result=result)


def _manifest(
    config: RunConfig,
    config_hash: str,
    model_name: str,
    all_samples: Sequence[Sample],
    selected: Sequence[Sample],
    seeded: list[str],
    started_at: datetime,
    t0: float,
    command: list[str] | None,
    repo_dir: str | Path | None,
) -> RunManifest:
    return RunManifest(
        run_id=make_run_id(config.name, started_at, config_hash),
        run_name=config.name,
        model_name=model_name,
        config_hash=config_hash,
        dataset=DatasetInfo(
            path=str(config.dataset.path),
            sha256=file_sha256(config.dataset.path),
            n_total=len(all_samples),
            n_used=len(selected),
            sample_ids_hash=canonical_hash([s.id for s in selected]),
        ),
        seed=config.seed,
        seeded=seeded,
        started_at=started_at,
        finished_at=utc_now(),
        duration_s=round(time.perf_counter() - t0, 6),
        command=command,
        git=git_info(repo_dir),
    )
