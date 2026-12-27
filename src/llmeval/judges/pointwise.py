"""Pointwise LLM judge: score one response at a time against a rubric.

`PointwiseJudge` is a regular `Metric`, so it drops into `run_eval` and YAML
configs next to EM or ROUGE:

    metrics:
      - name: judge
        as: correctness_judge
        params: {model: "openai:gpt-4o-mini", rubric: correctness, cache: .cache/judge.sqlite}

The rubric decides what the judge reads (reference answers, retrieved
context), and therefore what `requires` the runner checks before any call.
Scores are normalised to [0, 1]; the raw score, rationale and repair count
are returned as details and saved with each sample.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .._parallel import parallel_map
from ..metrics.base import Metric, MetricError, MetricInput, Requirement
from ..models import GenerationParams, ModelClient
from .base import JudgeCall, JudgeCaller, JudgeError, resolve_judge_client
from .parsing import JudgeParseError
from .prompts import pointwise_prompt
from .rubric import Rubric, get_rubric

log = logging.getLogger(__name__)

OnError = Literal["raise", "zero"]


class PointwiseReply(BaseModel):
    """What the judge must return. Field order matters: reasoning first (see prompts.py)."""

    model_config = ConfigDict(extra="ignore")

    reasoning: str = Field(min_length=1)
    score: int  # lax mode accepts 4, 4.0 and "4"; rejects 4.5

    @field_validator("score", mode="before")
    @classmethod
    def _no_bool(cls, v: Any) -> Any:
        if isinstance(v, bool):  # pydantic would read true as 1
            raise ValueError("score must be an integer, not a boolean")
        return v


class PointwiseVerdict(BaseModel):
    """One judged sample: raw and normalized score, the judge's reasoning, repairs and tokens."""

    sample_id: str
    score: int | None = None  # raw score on the rubric's scale
    normalized: float = 0.0
    reasoning: str = ""
    repairs: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    error: str | None = None

    def details(self) -> dict[str, Any]:
        out: dict[str, Any] = {"score": self.score, "reasoning": self.reasoning, "repairs": self.repairs}
        if self.error:
            out["error"] = self.error
        return out


class PointwiseJudge(Metric):
    """Scores one response on a rubric with an LLM judge. A regular Metric, registered as `judge`."""

    name = "judge"

    def __init__(
        self,
        model: str | ModelClient,
        rubric: str | Rubric | dict[str, Any] = "correctness",
        *,
        params: GenerationParams | dict[str, Any] | None = None,
        max_repairs: int = 1,
        concurrency: int = 4,
        on_error: OnError = "raise",
        cache: str | Path | None = None,
        **client_kwargs: Any,
    ) -> None:
        if on_error not in ("raise", "zero"):
            raise ValueError(f"on_error must be 'raise' or 'zero', got {on_error!r}")
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
            raise ValueError(f"concurrency must be a positive integer, got {concurrency!r}")
        self.rubric = get_rubric(rubric)
        self.name = f"judge_{self.rubric.name}"  # type: ignore[misc]
        if isinstance(params, dict):
            params = GenerationParams(**params)
        self.client = resolve_judge_client(model, cache=cache, **client_kwargs)
        self.caller = JudgeCaller(self.client, params, max_repairs=max_repairs)
        self.on_error = on_error
        self.concurrency = concurrency
        reqs = set()
        if self.rubric.uses_reference:
            reqs.add(Requirement.REFERENCES)
        if self.rubric.uses_context:
            reqs.add(Requirement.CONTEXT)
        self.requires = frozenset(reqs)  # type: ignore[misc]

    def _check(self, reply: PointwiseReply) -> None:
        r = self.rubric
        if not r.scale_min <= reply.score <= r.scale_max:
            raise JudgeParseError(f"score {reply.score} is outside the allowed range {r.scale_min} to {r.scale_max}")

    def judge(self, item: MetricInput) -> PointwiseVerdict:
        """Judge one item. Never raises for judge failures; they come back in `verdict.error`."""
        prompt = pointwise_prompt(self.rubric, item.input, item.prediction, item.references, item.context)
        try:
            reply, call = self.caller.ask(prompt, PointwiseReply, self._check)
        except JudgeError as e:
            return PointwiseVerdict(sample_id=item.sample_id, repairs=max(len(e.replies) - 1, 0), error=str(e))
        return self._verdict(item.sample_id, reply, call)

    def _verdict(self, sample_id: str, reply: PointwiseReply, call: JudgeCall) -> PointwiseVerdict:
        return PointwiseVerdict(
            sample_id=sample_id, score=reply.score, normalized=self.rubric.normalize(reply.score),
            reasoning=reply.reasoning, repairs=call.repairs, input_tokens=call.input_tokens,
            output_tokens=call.output_tokens, cached=call.cached,
        )

    def judge_batch(self, items: Sequence[MetricInput]) -> list[PointwiseVerdict]:
        workers = self.concurrency
        if self.client.max_concurrency is not None:
            workers = min(workers, self.client.max_concurrency)
        return parallel_map(self.judge, list(items), workers, name="llmeval-judge")

    def score(self, item: MetricInput) -> float:
        return self.score_batch([item])[0]

    def score_batch(self, items: Sequence[MetricInput]) -> list[float]:
        return self.score_batch_with_details(items)[0]

    def score_batch_with_details(
        self, items: Sequence[MetricInput]
    ) -> tuple[list[float], list[dict[str, Any] | None]]:
        verdicts = self.judge_batch(items)
        failed = [v for v in verdicts if v.error]
        if failed:
            if self.on_error == "raise":
                ids = ", ".join(repr(v.sample_id) for v in failed[:5])
                more = f" and {len(failed) - 5} more" if len(failed) > 5 else ""
                raise MetricError(f"{self.name}: judge failed on {len(failed)} of {len(verdicts)} sample(s) "
                                  f"({ids}{more}). First error: {failed[0].error}. "
                                  "Set on_error: zero to score failures as 0 instead.")
            log.warning("%s: judge failed on %d of %d samples; scoring them 0", self.name, len(failed), len(verdicts))
        repaired = sum(1 for v in verdicts if v.repairs)
        if repaired:
            log.info("%s: %d of %d replies needed a repair prompt", self.name, repaired, len(verdicts))
        return [v.normalized for v in verdicts], [v.details() for v in verdicts]
