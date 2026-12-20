"""RAG metrics: faithfulness, context recall, context precision, answer relevance.

All four are ordinary `Metric`s, so they work in `run_eval` and YAML configs:

    metrics:
      - name: faithfulness
        params: {model: "openai:gpt-4o-mini", cache: .cache/judge.sqlite}
      - name: faithfulness
        as: faithfulness_lexical
        params: {extractor: sentence, verifier: lexical}   # no model, no cost

What each one measures (Q = question, A = answer under test, C = retrieved
context, R = reference answer):

| metric             | reads    | score                                                        |
|--------------------|----------|--------------------------------------------------------------|
| faithfulness       | Q, A, C  | share of A's claims that C supports                          |
| context_recall     | Q, R, C  | share of R's claims that C supports (did retrieval find it?) |
| context_precision  | Q, R, C  | average precision of the useful chunks in C's ranking        |
| answer_relevance   | Q, A     | similarity of Q to questions generated back from A           |

The definitions follow RAGAS (Es et al., 2023, arXiv:2309.15217), with two
changes. The verifier must quote its evidence and the quote is checked
against the context, and every metric returns per-claim or per-chunk details
so a low score can be traced to the sentence that caused it.
"""

from __future__ import annotations

import logging
from abc import abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .._parallel import parallel_map
from ..judges.base import JudgeCaller, JudgeError, resolve_judge_client
from ..judges.parsing import JudgeParseError
from ..metrics.base import Metric, MetricError, MetricInput, Requirement
from ..metrics.embedding import Embedder, make_embedder, unit_rows
from ..models import GenerationParams, ModelClient
from .components import (
    ChunkRelevance,
    ClaimExtractor,
    ClaimVerdict,
    ClaimVerifier,
    LexicalChunkRelevance,
    LexicalClaimVerifier,
    LLMChunkRelevance,
    LLMClaimExtractor,
    LLMClaimVerifier,
    SentenceClaimExtractor,
    UnquotedSupport,
    Usage,
)
from .prompts import generate_questions_prompt

log = logging.getLogger(__name__)

OnError = Literal["raise", "zero"]


class RagScore(BaseModel):
    """One sample's result: the score, what explains it, and what it cost."""

    sample_id: str
    score: float = 0.0
    details: dict[str, Any] = Field(default_factory=dict)
    usage: Usage = Field(default_factory=Usage)
    error: str | None = None

    def full_details(self) -> dict[str, Any]:
        out = dict(self.details)
        if self.usage.calls:
            out["judge_usage"] = self.usage.model_dump()
        if self.error:
            out["error"] = self.error
        return out


class RagMetric(Metric):
    """Shared plumbing: an optional judge model, concurrency across samples, and error policy.

    The judge model is optional because every metric except answer
    relevance can run fully offline with its lexical parts. A metric
    configured with an LLM part and no model fails at construction, not
    halfway through a run.
    """

    def __init__(
        self,
        model: str | ModelClient | None = None,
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
        if model is None and (cache is not None or client_kwargs):
            raise TypeError(f"{self.name}: cache and client settings need a judge model; pass model=...")
        if isinstance(params, dict):
            params = GenerationParams(**params)
        self.client = resolve_judge_client(model, cache=cache, **client_kwargs) if model is not None else None
        self._caller = JudgeCaller(self.client, params, max_repairs=max_repairs) if self.client else None
        self.on_error = on_error
        self.concurrency = concurrency

    def caller(self, part: str) -> JudgeCaller:
        if self._caller is None:
            raise ValueError(f"{self.name}: {part} needs a judge model; pass model=... or choose an offline part")
        return self._caller

    @abstractmethod
    def evaluate(self, item: MetricInput) -> RagScore:
        """Score one item. May raise JudgeError; `score_batch_with_details` applies the error policy."""

    def _safe_evaluate(self, item: MetricInput) -> RagScore:
        try:
            return self.evaluate(item)
        except JudgeError as e:
            return RagScore(sample_id=item.sample_id, error=str(e))

    def evaluate_batch(self, items: Sequence[MetricInput]) -> list[RagScore]:
        workers = self.concurrency
        if self.client is not None and self.client.max_concurrency is not None:
            workers = min(workers, self.client.max_concurrency)
        return parallel_map(self._safe_evaluate, list(items), workers, name=f"llmeval-{self.name}")

    def score(self, item: MetricInput) -> float:
        return self.score_batch([item])[0]

    def score_batch(self, items: Sequence[MetricInput]) -> list[float]:
        return self.score_batch_with_details(items)[0]

    def score_batch_with_details(
        self, items: Sequence[MetricInput]
    ) -> tuple[list[float], list[dict[str, Any] | None]]:
        results = self.evaluate_batch(items)
        failed = [r for r in results if r.error]
        if failed:
            if self.on_error == "raise":
                ids = ", ".join(repr(r.sample_id) for r in failed[:5])
                more = f" and {len(failed) - 5} more" if len(failed) > 5 else ""
                raise MetricError(f"{self.name}: judge failed on {len(failed)} of {len(results)} sample(s) "
                                  f"({ids}{more}). First error: {failed[0].error}. "
                                  "Set on_error: zero to score failures as 0 instead.")
            log.warning("%s: judge failed on %d of %d samples; scoring them 0", self.name, len(failed), len(results))
        return [r.score for r in results], [r.full_details() for r in results]


def _verdict_details(verdicts: Sequence[ClaimVerdict]) -> dict[str, Any]:
    counts = {label: sum(v.label == label for v in verdicts) for label in ("supported", "contradicted", "not_found")}
    return {
        "n_claims": len(verdicts),
        **{f"n_{k}": n for k, n in counts.items()},
        # "supported" verdicts whose quote could not be found in the context
        "n_unverified_support": sum(v.label == "supported" and v.evidence_found is False for v in verdicts),
        "claims": [v.model_dump(exclude_defaults=True) for v in verdicts],
    }


def _build_extractor(metric: RagMetric, kind: str, max_claims: int) -> ClaimExtractor:
    if kind == "sentence":
        return SentenceClaimExtractor()
    if kind == "llm":
        return LLMClaimExtractor(metric.caller("extractor 'llm'"), max_claims=max_claims)
    raise ValueError(f"{metric.name}: unknown extractor {kind!r}; use 'llm' or 'sentence'")


def _build_verifier(metric: RagMetric, kind: str, *, threshold: float, batch_size: int,
                    unquoted_support: UnquotedSupport) -> ClaimVerifier:
    if kind == "lexical":
        return LexicalClaimVerifier(threshold=threshold)
    if kind == "llm":
        return LLMClaimVerifier(metric.caller("verifier 'llm'"), batch_size=batch_size,
                                unquoted_support=unquoted_support)
    raise ValueError(f"{metric.name}: unknown verifier {kind!r}; use 'llm' or 'lexical'")


def _check_unit(name: str, value: float) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return value


class _ClaimSupportMetric(RagMetric):
    """Extract claims from some text, verify them against the context, score the supported share."""

    def __init__(
        self,
        model: str | ModelClient | None = None,
        *,
        extractor: str = "llm",
        verifier: str = "llm",
        lexical_threshold: float = 0.75,
        batch_size: int = 10,
        unquoted_support: UnquotedSupport = "count",
        max_claims: int = 50,
        no_claims_score: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(model, **kwargs)
        self.extractor = _build_extractor(self, extractor, max_claims)
        self.verifier = _build_verifier(self, verifier, threshold=lexical_threshold, batch_size=batch_size,
                                        unquoted_support=unquoted_support)
        self.no_claims_score = _check_unit("no_claims_score", no_claims_score)

    @abstractmethod
    def _text(self, item: MetricInput) -> str: ...

    def evaluate(self, item: MetricInput) -> RagScore:
        claims, usage = self.extractor.extract(item.input, self._text(item))
        if not claims:
            return RagScore(sample_id=item.sample_id, score=self.no_claims_score, usage=usage,
                            details={"n_claims": 0, "no_claims": True})
        verdicts, verify_usage = self.verifier.verify(claims, item.context)
        usage.merge(verify_usage)
        supported = sum(v.label == "supported" for v in verdicts)
        return RagScore(sample_id=item.sample_id, score=supported / len(verdicts), usage=usage,
                        details=_verdict_details(verdicts))


class FaithfulnessMetric(_ClaimSupportMetric):
    """Share of the answer's claims that the retrieved context supports.

    An answer with no claims ("I don't know") scores `no_claims_score`,
    1.0 by default: it asserts nothing the context fails to support. Set it
    to 0 if abstaining should count against the system; either way the
    sample is marked `no_claims` in its details, and answer relevance is the
    metric that penalises evasive answers.
    """

    name = "faithfulness"
    requires = frozenset({Requirement.CONTEXT})

    def _text(self, item: MetricInput) -> str:
        return item.prediction


class ContextRecallMetric(_ClaimSupportMetric):
    """Share of the reference answer's claims that the retrieved context supports.

    Measures retrieval, not generation: a low score means the answer could
    not have been fully grounded whatever the model did. Uses the first
    reference only, because RAG references are usually one long answer and
    scoring every reference would multiply judge calls.
    """

    name = "context_recall"
    requires = frozenset({Requirement.CONTEXT, Requirement.REFERENCES})

    def _text(self, item: MetricInput) -> str:
        return item.references[0]


def average_precision(relevant: Sequence[bool]) -> float:
    """Mean of precision@k over the ranks k that hold a relevant item; 0 if none are relevant.

    Rewards rankings that put useful chunks first: [T, F] scores 1.0, [F, T] scores 0.5.
    """
    hits = 0
    total = 0.0
    for k, rel in enumerate(relevant, start=1):
        if rel:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


class ContextPrecisionMetric(RagMetric):
    """Are the useful chunks ranked first? Average precision over the context's order.

    The context list is taken in retrieval order (most similar first), which
    is how `Sample.context` should be stored.
    """

    name = "context_precision"
    requires = frozenset({Requirement.CONTEXT, Requirement.REFERENCES})

    def __init__(self, model: str | ModelClient | None = None, *, relevance: str = "llm",
                 lexical_threshold: float = 0.5, **kwargs: Any) -> None:
        super().__init__(model, **kwargs)
        self.relevance: ChunkRelevance
        if relevance == "lexical":
            self.relevance = LexicalChunkRelevance(threshold=lexical_threshold)
        elif relevance == "llm":
            self.relevance = LLMChunkRelevance(self.caller("relevance 'llm'"))
        else:
            raise ValueError(f"{self.name}: unknown relevance {relevance!r}; use 'llm' or 'lexical'")

    def evaluate(self, item: MetricInput) -> RagScore:
        flags, usage = self.relevance.judge(item.input, item.references[0], item.context)
        return RagScore(sample_id=item.sample_id, score=average_precision(flags), usage=usage,
                        details={"relevant": flags, "n_relevant": sum(flags), "n_chunks": len(flags)})


class QuestionsReply(BaseModel):
    model_config = ConfigDict(extra="ignore")

    questions: list[str]
    noncommittal: bool = Field(strict=True)


class AnswerRelevanceMetric(RagMetric):
    """Does the answer address the question that was asked?

    The judge writes `n_questions` questions the answer would reply to; the
    score is the mean cosine similarity between those and the real question
    (clipped to [0, 1]). An answer that drifts to a neighbouring topic gets
    back questions about that topic and a lower score. A noncommittal answer
    scores 0, so this metric is where abstention is penalised.

    The score depends on the embedder: use a sentence encoder ("st", the
    default) for real runs. "hashing" only measures character overlap.
    """

    name = "answer_relevance"
    requires = frozenset()

    def __init__(self, model: str | ModelClient | None = None, *, n_questions: int = 3,
                 embedder: str | Embedder = "st", **kwargs: Any) -> None:
        super().__init__(model, **kwargs)
        if n_questions < 1:
            raise ValueError(f"n_questions must be >= 1, got {n_questions}")
        self.n_questions = n_questions
        self._ask = self.caller("answer_relevance")
        self.embedder = make_embedder(embedder)

    def _check(self, reply: QuestionsReply) -> None:
        if not reply.noncommittal and not [q for q in reply.questions if q.strip()]:
            raise JudgeParseError("the questions list is empty; write at least one question")

    def evaluate(self, item: MetricInput) -> RagScore:
        usage = Usage()
        if not item.prediction.strip():
            return RagScore(sample_id=item.sample_id, score=0.0, details={"empty_answer": True})
        reply, call = self._ask.ask(generate_questions_prompt(item.prediction, self.n_questions),
                                    QuestionsReply, self._check)
        usage.add(call)
        questions = [q.strip() for q in reply.questions if q.strip()][: self.n_questions]
        if reply.noncommittal:
            return RagScore(sample_id=item.sample_id, score=0.0, usage=usage,
                            details={"noncommittal": True, "questions": questions})
        vectors = self.embedder.embed([item.input, *questions])
        if vectors.shape[0] != len(questions) + 1 or not np.all(np.isfinite(vectors)):
            raise MetricError(f"embedder {self.embedder.name} returned bad output for sample {item.sample_id!r}")
        unit = unit_rows(vectors)
        sims = np.clip(unit[1:] @ unit[0], 0.0, 1.0)
        return RagScore(sample_id=item.sample_id, score=float(np.mean(sims)), usage=usage,
                        details={"noncommittal": False, "questions": questions,
                                 "similarities": [round(float(s), 4) for s in sims]})
