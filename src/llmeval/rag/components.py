"""The building blocks of the RAG metrics: claim extractors, claim verifiers, chunk relevance.

Each block has an LLM implementation and a deterministic one:

| block            | LLM                    | offline                    |
|------------------|------------------------|----------------------------|
| claim extraction | `LLMClaimExtractor`    | `SentenceClaimExtractor`   |
| claim checking   | `LLMClaimVerifier`     | `LexicalClaimVerifier`     |
| chunk relevance  | `LLMChunkRelevance`    | `LexicalChunkRelevance`    |

The metrics in `metrics.py` are built from these, so "faithfulness with an
LLM verifier" and "faithfulness with a lexical verifier" are the same metric
with a different part plugged in. The offline versions run in CI with no
model, and they are the cheap baselines that experiment 2 compares the LLM
versions against.

Every block returns `Usage` alongside its result, so the metrics can report
how many judge calls and tokens each sample cost.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..judges.base import JudgeCall, JudgeCaller
from ..judges.parsing import JudgeParseError
from .prompts import chunk_relevance_prompt, extract_claims_prompt, verify_claims_prompt
from .text import content_tokens, numbers, quote_in_context, split_sentences, tokens

Label = Literal["supported", "contradicted", "not_found"]


class Usage(BaseModel):
    """Judge calls and tokens spent on one sample, summed over every block that ran."""

    calls: int = 0
    repairs: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, call: JudgeCall) -> None:
        self.calls += len(call.replies)
        self.repairs += call.repairs
        self.input_tokens += call.input_tokens
        self.output_tokens += call.output_tokens

    def merge(self, other: Usage) -> None:
        self.calls += other.calls
        self.repairs += other.repairs
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


class ClaimVerdict(BaseModel):
    """One claim checked against the context: label, reasoning, evidence quote and whether the quote was found."""

    claim: str
    label: Label
    reasoning: str = ""
    evidence: str = ""
    # Whether `evidence` was found in the context. None when there is no quote to check.
    evidence_found: bool | None = None


# ---------------------------------------------------------------- extraction


class ClaimExtractor(Protocol):
    """Splits a text into claims. LLM and sentence-splitting versions exist."""

    name: str

    def extract(self, question: str, text: str) -> tuple[list[str], Usage]: ...


class SentenceClaimExtractor:
    """One claim per sentence or list item. No model call.

    Coarser than an LLM extractor: "X won in 1903 and 1911" stays one claim,
    so one wrong year fails the whole sentence. That makes it a lower bound
    on granularity, which is fine for a baseline and for offline tests.
    Fragments with fewer than `min_words` words ("No.", "Sure!") are dropped,
    since they can't be checked on their own. It can't tell an abstention
    ("I don't know.") from a claim; the LLM extractor can.
    """

    name = "sentence"

    def __init__(self, min_words: int = 2) -> None:
        if min_words < 1:
            raise ValueError(f"min_words must be >= 1, got {min_words}")
        self.min_words = min_words

    def extract(self, question: str, text: str) -> tuple[list[str], Usage]:
        return [s for s in split_sentences(text) if len(tokens(s)) >= self.min_words], Usage()


class ClaimsReply(BaseModel):
    model_config = ConfigDict(extra="ignore")

    claims: list[str]

    @field_validator("claims")
    @classmethod
    def _clean(cls, v: list[str]) -> list[str]:
        # Drop blanks and exact repeats; keep order. Repeats would double-count a claim.
        return list(dict.fromkeys(c.strip() for c in v if c and c.strip()))


class LLMClaimExtractor:
    """Asks the judge model to split text into atomic, self-contained claims."""

    name = "llm"

    def __init__(self, caller: JudgeCaller, max_claims: int = 50) -> None:
        if max_claims < 1:
            raise ValueError(f"max_claims must be >= 1, got {max_claims}")
        self.caller = caller
        self.max_claims = max_claims

    def _check(self, reply: ClaimsReply) -> None:
        if len(reply.claims) > self.max_claims:
            raise JudgeParseError(f"you returned {len(reply.claims)} claims; return at most {self.max_claims}, "
                                  "merging the least important ones")

    def extract(self, question: str, text: str) -> tuple[list[str], Usage]:
        usage = Usage()
        if not text.strip():
            return [], usage  # nothing to split; don't pay for a call
        reply, call = self.caller.ask(extract_claims_prompt(question, text), ClaimsReply, self._check)
        usage.add(call)
        return reply.claims, usage


# ---------------------------------------------------------------- verification


class ClaimVerifier(Protocol):
    """Labels each claim supported, contradicted or not_found against the context."""

    name: str

    def verify(self, claims: Sequence[str], context: Sequence[str]) -> tuple[list[ClaimVerdict], Usage]: ...


class LexicalClaimVerifier:
    """Supported if one context sentence holds enough of the claim's content words.

    Two rules on top of plain word overlap:
    - every number in the claim must appear in that same sentence, so
      "founded in 1998" is not supported by "founded in 1989";
    - the claim and the passage must agree on negation (both have a word
      like "not"/"no"/"never", or neither does), so "is toxic" and
      "is not toxic" never support each other. This also rejects some true
      matches ("X is visible" against "X is visible, not hidden"), which is
      the side a faithfulness check should err on.
    It cannot detect contradictions, so it never returns "contradicted".
    It is a cheap baseline that ignores paraphrase, not a substitute for a judge.
    """

    name = "lexical"
    _NEGATIONS = frozenset({"not", "no", "never", "none", "neither", "nor", "without", "cannot"})

    def __init__(self, threshold: float = 0.75) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self.threshold = threshold

    def _check(self, claim: str, sentences: Sequence[str]) -> tuple[bool, str, str]:
        """(supported, best sentence, explanation)."""
        want = set(content_tokens(claim))
        if not want:
            return False, "", "the claim has no content words to match"
        nums = numbers(claim)
        negated = bool(want & self._NEGATIONS)
        best, best_sentence, best_blocker = -1.0, "", ""
        for sentence in sentences:
            have = set(content_tokens(sentence))
            # "no" in the claim and "not" in the context are the same negation, so match them as one token
            coverage = len(want & have | (want & self._NEGATIONS if have & self._NEGATIONS else set())) / len(want)
            missing_nums = sorted(nums - numbers(sentence))
            blocker = ""
            if missing_nums:
                blocker = f"number(s) {', '.join(missing_nums)} not in that passage"
            elif negated != bool(have & self._NEGATIONS):
                blocker = "the claim is negated and that passage is not" if negated else \
                    "that passage is negated and the claim is not"
            # Rank unblocked matches above blocked ones, then by coverage.
            if (not blocker, coverage) > (not best_blocker, best) or best < 0:
                best, best_sentence, best_blocker = coverage, sentence, blocker
        if best < 0:
            return False, "", "the context is empty"
        why = f"best context sentence covers {best:.0%} of the claim's content words"
        if best_blocker:
            return False, best_sentence, f"{why}, but {best_blocker}"
        return best >= self.threshold, best_sentence, why

    def verify(self, claims: Sequence[str], context: Sequence[str]) -> tuple[list[ClaimVerdict], Usage]:
        # Single sentences plus adjacent pairs within a chunk, so a claim that combines
        # "Eiffel's company built the tower. Its design was credited to Koechlin." can match.
        sentences: list[str] = []
        for chunk in context:
            split = split_sentences(chunk)
            sentences += split
            sentences += [f"{a} {b}" for a, b in pairwise(split)]
        out = []
        for claim in claims:
            ok, sentence, why = self._check(claim, sentences)
            out.append(ClaimVerdict(
                claim=claim, label="supported" if ok else "not_found", reasoning=why,
                evidence=sentence if ok else "", evidence_found=True if ok else None,
            ))
        return out, Usage()


class VerdictItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    claim: int
    reasoning: str = ""
    verdict: Label
    evidence: str = ""

    @field_validator("evidence", mode="before")
    @classmethod
    def _none_is_empty(cls, v: object) -> object:
        return "" if v is None else v


class VerdictsReply(BaseModel):
    model_config = ConfigDict(extra="ignore")

    verdicts: list[VerdictItem]


def _check_numbering(numbers_seen: Sequence[int], n: int, what: str) -> None:
    """Raise JudgeParseError unless the reply numbers its entries exactly 1..n."""
    if sorted(numbers_seen) != list(range(1, n + 1)):
        raise JudgeParseError(f"expected exactly one verdict for each {what} numbered 1 to {n}, "
                              f"got numbers {list(numbers_seen)}")


UnquotedSupport = Literal["count", "reject"]


class LLMClaimVerifier:
    """Checks claims against the context with the judge model, `batch_size` claims per call.

    The judge must quote its evidence, and the quote is checked against the
    context. With `unquoted_support="reject"`, a "supported" verdict whose
    quote isn't in the context is downgraded to "not_found": the judge said
    it found support but can't point to it. With "count" (the default) the
    verdict stands and the mismatch is only recorded, because small models
    often paraphrase quotes that are otherwise right.
    """

    name = "llm"

    def __init__(self, caller: JudgeCaller, batch_size: int = 10, unquoted_support: UnquotedSupport = "count") -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if unquoted_support not in ("count", "reject"):
            raise ValueError(f"unquoted_support must be 'count' or 'reject', got {unquoted_support!r}")
        self.caller = caller
        self.batch_size = batch_size
        self.unquoted_support = unquoted_support

    def verify(self, claims: Sequence[str], context: Sequence[str]) -> tuple[list[ClaimVerdict], Usage]:
        usage = Usage()
        out: list[ClaimVerdict] = []
        joined = "\n\n".join(context)
        for start in range(0, len(claims), self.batch_size):
            batch = list(claims[start:start + self.batch_size])

            def check(reply: VerdictsReply, n: int = len(batch)) -> None:
                _check_numbering([v.claim for v in reply.verdicts], n, "claim")

            reply, call = self.caller.ask(verify_claims_prompt(batch, context), VerdictsReply, check)
            usage.add(call)
            for item in sorted(reply.verdicts, key=lambda v: v.claim):
                out.append(self._verdict(batch[item.claim - 1], item, joined))
        return out, usage

    def _verdict(self, claim: str, item: VerdictItem, context: str) -> ClaimVerdict:
        found = quote_in_context(item.evidence, context) if item.evidence.strip() else None
        label: Label = item.verdict
        reasoning = item.reasoning
        if label == "supported" and not found and self.unquoted_support == "reject":
            label = "not_found"
            reasoning = f"{reasoning} [downgraded: evidence quote not found in the context]".strip()
        return ClaimVerdict(claim=claim, label=label, reasoning=reasoning, evidence=item.evidence,
                            evidence_found=found)


# ---------------------------------------------------------------- chunk relevance


class ChunkRelevance(Protocol):
    name: str

    def judge(self, question: str, reference: str, chunks: Sequence[str]) -> tuple[list[bool], Usage]: ...


class LexicalChunkRelevance:
    """A chunk is relevant if it contains at least `threshold` of the reference's content words."""

    name = "lexical"

    def __init__(self, threshold: float = 0.5) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self.threshold = threshold

    def judge(self, question: str, reference: str, chunks: Sequence[str]) -> tuple[list[bool], Usage]:
        want = set(content_tokens(reference))
        if not want:
            return [False] * len(chunks), Usage()
        return [len(want & set(content_tokens(c))) / len(want) >= self.threshold for c in chunks], Usage()


class RelevanceItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    passage: int
    reasoning: str = ""
    useful: bool = Field(strict=True)  # "yes" or 1 is a format slip worth a repair, not a verdict


class RelevanceReply(BaseModel):
    model_config = ConfigDict(extra="ignore")

    verdicts: list[RelevanceItem]


class LLMChunkRelevance:
    """Asks the judge which retrieved passages the reference answer actually uses. One call per sample."""

    name = "llm"

    def __init__(self, caller: JudgeCaller) -> None:
        self.caller = caller

    def judge(self, question: str, reference: str, chunks: Sequence[str]) -> tuple[list[bool], Usage]:
        usage = Usage()
        if not chunks:
            return [], usage

        def check(reply: RelevanceReply) -> None:
            _check_numbering([v.passage for v in reply.verdicts], len(chunks), "passage")

        reply, call = self.caller.ask(chunk_relevance_prompt(question, reference, chunks), RelevanceReply, check)
        usage.add(call)
        return [v.useful for v in sorted(reply.verdicts, key=lambda v: v.passage)], usage
