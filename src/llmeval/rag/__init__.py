"""RAG evaluation: claim-level faithfulness, context recall and precision, answer relevance.

    from llmeval.rag import FaithfulnessMetric
    faith = FaithfulnessMetric("openai:gpt-4o-mini", cache=".cache/judge.sqlite")
    offline = FaithfulnessMetric(extractor="sentence", verifier="lexical")  # no model

The metrics are also registered by name ("faithfulness", "context_recall",
"context_precision", "answer_relevance"), so YAML configs can use them.
"""

from .components import (
    ClaimExtractor,
    ClaimVerdict,
    ClaimVerifier,
    LexicalChunkRelevance,
    LexicalClaimVerifier,
    LLMChunkRelevance,
    LLMClaimExtractor,
    LLMClaimVerifier,
    SentenceClaimExtractor,
    Usage,
)
from .metrics import (
    AnswerRelevanceMetric,
    ContextPrecisionMetric,
    ContextRecallMetric,
    FaithfulnessMetric,
    RagMetric,
    RagScore,
    average_precision,
)
from .text import quote_in_context, split_sentences

__all__ = [
    "AnswerRelevanceMetric",
    "ClaimExtractor",
    "ClaimVerdict",
    "ClaimVerifier",
    "ContextPrecisionMetric",
    "ContextRecallMetric",
    "FaithfulnessMetric",
    "LLMChunkRelevance",
    "LLMClaimExtractor",
    "LLMClaimVerifier",
    "LexicalChunkRelevance",
    "LexicalClaimVerifier",
    "RagMetric",
    "RagScore",
    "SentenceClaimExtractor",
    "Usage",
    "average_precision",
    "quote_in_context",
    "split_sentences",
]
