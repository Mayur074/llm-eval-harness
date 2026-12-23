"""Core data types shared across the harness."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from .usage import RunStats


class Sample(BaseModel):
    """One evaluation example: an input and (optionally) one or more reference answers."""

    id: str
    input: str
    references: list[str] = Field(default_factory=list)
    context: list[str] = Field(default_factory=list)  # retrieved passages, used by RAG evals later
    metadata: dict[str, Any] = Field(default_factory=dict)


class Prediction(BaseModel):
    """What a model produced for a sample."""

    sample_id: str
    output: str
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    wait_s: float = 0.0  # part of latency_s spent in the rate limiter or retry backoff
    retries: int = 0
    error: str | None = None


class SampleResult(BaseModel):
    """Scores for a single sample."""

    sample_id: str
    input: str
    output: str
    references: list[str]
    scores: dict[str, float]
    # the sample's metadata, copied so reports can slice by it; empty in runs saved before it existed
    metadata: dict[str, Any] = Field(default_factory=dict)
    # metric name -> what the metric chose to explain (judge rationale, raw score, repairs)
    details: dict[str, dict[str, Any]] = Field(default_factory=dict)
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    wait_s: float = 0.0  # part of latency_s spent in the rate limiter or retry backoff
    retries: int = 0
    error: str | None = None


class RunResult(BaseModel):
    """All per-sample results for a run plus aggregate scores."""

    model_name: str
    dataset_name: str
    samples: list[SampleResult]
    aggregates: dict[str, float]
    n_errors: int = 0
    n_cached: int = 0
    params: dict[str, Any] = Field(default_factory=dict)  # generation params used for the run
    stats: RunStats | None = None  # latency, tokens, cost; None in runs saved before it existed
