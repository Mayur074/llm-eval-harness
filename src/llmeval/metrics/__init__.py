"""Metrics: a registry of scorers that return a float in [0, 1] per sample.

    from llmeval.metrics import get_metric, list_metrics
    rouge = get_metric("rouge_l")
    emb = get_metric("embedding_similarity", embedder="hashing")
    judge = get_metric("judge", model="openai:gpt-4o-mini", rubric="correctness")
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .base import (
    FunctionMetric,
    Metric,
    MetricError,
    MetricInput,
    MetricRequirementError,
    Requirement,
    check_requirements,
    check_score,
)
from .bleu import BleuMetric, corpus_bleu, sentence_bleu, tokenize_13a
from .embedding import (
    Embedder,
    EmbeddingSimilarityMetric,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    make_embedder,
)
from .registry import (
    MetricRegistry,
    UnknownMetricError,
    default_registry,
    get_metric,
    list_metrics,
    register_metric,
)
from .rouge import RougeLMetric, RougeNMetric, lcs_length, rouge_l, rouge_n
from .text import best_over_references, exact_match, normalize, token_f1

MetricFn = Callable[[str, list[str]], float]


def em(prediction: str, references: list[str]) -> float:
    """Exact match after SQuAD normalization, best over the references."""
    return best_over_references(exact_match, prediction, references)


def f1(prediction: str, references: list[str]) -> float:
    """SQuAD token F1, best over the references."""
    return best_over_references(token_f1, prediction, references)


register_metric("exact_match", lambda: FunctionMetric("exact_match", em))
register_metric("f1", lambda: FunctionMetric("f1", f1))
register_metric("bleu", BleuMetric)
register_metric("rouge_l", RougeLMetric)
register_metric("rouge_1", lambda: RougeNMetric(1))
register_metric("rouge_2", lambda: RougeNMetric(2))
register_metric("embedding_similarity", EmbeddingSimilarityMetric)


def _judge(**kwargs: Any) -> Metric:
    # Imported here because llmeval.judges imports llmeval.metrics.base.
    from ..judges import PointwiseJudge

    return PointwiseJudge(**kwargs)


register_metric("judge", _judge)


def _rag(cls_name: str) -> Callable[..., Metric]:
    # Same import-cycle reason as above: llmeval.rag builds on llmeval.judges.
    def factory(**kwargs: Any) -> Metric:
        from .. import rag

        return getattr(rag, cls_name)(**kwargs)  # type: ignore[no-any-return]

    return factory


register_metric("faithfulness", _rag("FaithfulnessMetric"))
register_metric("context_recall", _rag("ContextRecallMetric"))
register_metric("context_precision", _rag("ContextPrecisionMetric"))
register_metric("answer_relevance", _rag("AnswerRelevanceMetric"))

__all__ = [
    "BleuMetric",
    "Embedder",
    "EmbeddingSimilarityMetric",
    "FunctionMetric",
    "HashingEmbedder",
    "Metric",
    "MetricError",
    "MetricFn",
    "MetricInput",
    "MetricRegistry",
    "MetricRequirementError",
    "Requirement",
    "RougeLMetric",
    "RougeNMetric",
    "SentenceTransformerEmbedder",
    "UnknownMetricError",
    "check_requirements",
    "check_score",
    "corpus_bleu",
    "default_registry",
    "em",
    "exact_match",
    "f1",
    "get_metric",
    "lcs_length",
    "list_metrics",
    "make_embedder",
    "normalize",
    "register_metric",
    "rouge_l",
    "rouge_n",
    "sentence_bleu",
    "token_f1",
    "tokenize_13a",
]
