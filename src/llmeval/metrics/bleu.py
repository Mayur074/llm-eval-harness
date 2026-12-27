"""BLEU (Papineni et al., 2002), written to match sacrebleu's defaults.

Tokenization is mteval-v13a and sentence-level scores use the "exp"
smoothing from sacrebleu (Chen and Cherry, 2014, method 3 in NIST form)
with effective order, so short outputs don't get a hard zero for missing
4-grams. The test suite checks agreement with sacrebleu when it is
installed.

Mean sentence BLEU is not corpus BLEU: corpus BLEU sums n-gram counts over
all segments before taking precisions. `corpus_bleu` is provided for
reporting a single corpus number; the per-sample `BleuMetric` is what the
runner aggregates and what the bootstrap will resample.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from functools import lru_cache

from pydantic import BaseModel

from .base import Metric, MetricInput

MAX_ORDER = 4

# mteval-v13a rules, as implemented in sacrebleu's TokenizerRegexp
_13A_RULES = [
    (re.compile(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])"), r" \1 "),  # most ASCII punctuation
    (re.compile(r"([^0-9])([\.,])"), r"\1 \2 "),  # period/comma unless preceded by a digit
    (re.compile(r"([\.,])([^0-9])"), r" \1 \2"),  # period/comma unless followed by a digit
    (re.compile(r"([0-9])(-)"), r"\1 \2 "),  # dash after a digit
]


@lru_cache(maxsize=2**16)
def tokenize_13a(line: str) -> tuple[str, ...]:
    line = line.replace("<skipped>", "").replace("-\n", "").replace("\n", " ")
    if "&" in line:
        line = line.replace("&quot;", '"').replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    line = f" {line} "
    for pattern, repl in _13A_RULES:
        line = pattern.sub(repl, line)
    return tuple(line.split())


def _ngrams(tokens: Sequence[str], max_order: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[i:i + n]) for n in range(1, max_order + 1) for i in range(len(tokens) - n + 1))


class BleuStats(BaseModel):
    """Sufficient statistics for BLEU. Add them across segments for corpus BLEU."""

    hyp_len: int = 0
    ref_len: int = 0
    correct: tuple[int, ...] = (0,) * MAX_ORDER
    total: tuple[int, ...] = (0,) * MAX_ORDER

    def __add__(self, other: BleuStats) -> BleuStats:
        return BleuStats(
            hyp_len=self.hyp_len + other.hyp_len,
            ref_len=self.ref_len + other.ref_len,
            correct=tuple(a + b for a, b in zip(self.correct, other.correct, strict=True)),
            total=tuple(a + b for a, b in zip(self.total, other.total, strict=True)),
        )


def segment_stats(hypothesis: str, references: Sequence[str], lowercase: bool = False,
                  max_order: int = MAX_ORDER) -> BleuStats:
    if not references:
        raise ValueError("BLEU needs at least one reference")
    prep = (lambda s: s.lower()) if lowercase else (lambda s: s)
    hyp = tokenize_13a(prep(hypothesis))
    refs = [tokenize_13a(prep(r)) for r in references]

    # closest reference length, ties go to the shorter one (sacrebleu / mteval behaviour)
    ref_len = min((abs(len(r) - len(hyp)), len(r)) for r in refs)[1]

    max_ref_counts: Counter[tuple[str, ...]] = Counter()
    for r in refs:
        max_ref_counts |= _ngrams(r, max_order)  # | keeps the max count per n-gram (clipping)

    hyp_counts = _ngrams(hyp, max_order)
    correct = [0] * max_order
    total = [max(0, len(hyp) - n) for n in range(max_order)]
    for gram, count in hyp_counts.items():
        correct[len(gram) - 1] += min(count, max_ref_counts[gram])
    return BleuStats(hyp_len=len(hyp), ref_len=ref_len, correct=tuple(correct), total=tuple(total))


def bleu_from_stats(stats: BleuStats, smooth: bool = True, effective_order: bool = True) -> float:
    """BLEU in [0, 1] from summed statistics.

    smooth=True is sacrebleu's "exp" method. effective_order=True skips n-gram
    orders the hypothesis is too short to have (sacrebleu's sentence default).
    smooth=False, effective_order=False is the original unsmoothed BLEU.
    """
    if stats.hyp_len == 0 or not any(stats.correct):
        return 0.0
    log_precisions: list[float] = []
    smooth_factor = 1.0
    for correct, total in zip(stats.correct, stats.total, strict=True):
        if total == 0:
            if effective_order:
                break  # hypothesis too short to have n-grams of this order: don't count it
            return 0.0
        if correct == 0:
            if not smooth:
                return 0.0
            smooth_factor *= 2
            log_precisions.append(math.log(1.0 / (smooth_factor * total)))
        else:
            log_precisions.append(math.log(correct / total))
    bp = 1.0 if stats.hyp_len >= stats.ref_len else math.exp(1 - stats.ref_len / stats.hyp_len)
    return bp * math.exp(sum(log_precisions) / len(log_precisions))


def sentence_bleu(hypothesis: str, references: Sequence[str], lowercase: bool = False) -> float:
    """Smoothed sentence BLEU with 13a tokenization against one or more references, in [0, 1]."""
    return bleu_from_stats(segment_stats(hypothesis, references, lowercase))


def corpus_bleu(hypotheses: Sequence[str], references: Sequence[Sequence[str]], lowercase: bool = False) -> float:
    """Corpus BLEU: one reference list per hypothesis.

    Same settings as `sacrebleu.corpus_bleu` defaults: "exp" smoothing, no effective order.
    """
    if len(hypotheses) != len(references):
        raise ValueError(f"{len(hypotheses)} hypotheses but {len(references)} reference lists")
    stats = BleuStats()
    for hyp, refs in zip(hypotheses, references, strict=True):
        stats = stats + segment_stats(hyp, refs, lowercase)
    return bleu_from_stats(stats, smooth=True, effective_order=False)


class BleuMetric(Metric):
    """Smoothed sentence BLEU against all references at once (multi-reference BLEU)."""

    name = "bleu"

    def __init__(self, lowercase: bool = False) -> None:
        self.lowercase = lowercase

    def score(self, item: MetricInput) -> float:
        return sentence_bleu(item.prediction, item.references, self.lowercase)
