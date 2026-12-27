"""Pairwise LLM judge: which of two responses is better?

Pairwise comparison is usually more reliable than absolute scores (people and
models are better at "A or B" than at "is this a 3 or a 4"), but judges have
a known position bias: they favour whichever answer they read first, or
second, depending on the model. `PairwiseJudge` handles this with `order`:

- "both" (default): judge (a, b) and (b, a). If the two verdicts agree, that
  is the result; if they disagree, the result is a tie and `consistent` is
  False. This doubles the cost and is the only mode that measures bias.
- "random": one call per item with the order chosen by a seeded coin flip
  per sample id. Bias averages out across items instead of being removed.
- "fixed": always (a, b). Only for measuring bias on purpose.

Verdicts are always reported in terms of the caller's a and b, never the
display order.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .._parallel import parallel_map
from ..models import GenerationParams, ModelClient
from ..types import RunResult, Sample
from .base import JudgeCaller, JudgeError, resolve_judge_client
from .prompts import pairwise_prompt
from .rubric import Rubric, get_rubric

log = logging.getLogger(__name__)

Order = Literal["both", "random", "fixed"]
Side = Literal["a", "b"]
Outcome = Literal["a", "b", "tie"]


class PairwiseReply(BaseModel):
    """What a pairwise judge must return. Reasoning comes before the verdict, as in the pointwise schema."""

    model_config = ConfigDict(extra="ignore")

    reasoning: str = Field(min_length=1)
    winner: Literal["A", "B", "tie"]

    @field_validator("winner", mode="before")
    @classmethod
    def _normalise(cls, v: Any) -> Any:
        # "a", " B ", "Tie", "TIE" are all unambiguous; anything else goes back to the judge.
        if isinstance(v, str):
            t = v.strip()
            return "tie" if t.lower() == "tie" else t.upper()
        return v


class PairwiseItem(BaseModel):
    """One comparison: the same input answered two ways."""

    model_config = ConfigDict(frozen=True)

    sample_id: str
    input: str
    a: str
    b: str
    references: tuple[str, ...] = ()
    context: tuple[str, ...] = ()


class PairwiseVerdict(BaseModel):
    """One judge call. `winner` is in the caller's terms; `first` says which response was shown first."""

    first: Side
    winner: Outcome
    reasoning: str
    repairs: int = 0
    cached: bool = False

    @property
    def picked_first(self) -> bool | None:
        """True if the judge chose the response it read first; None for a tie."""
        return None if self.winner == "tie" else self.winner == self.first


class PairwiseResult(BaseModel):
    """The outcome for one pair after order handling; with order="both", an inconsistent pair is a tie."""

    sample_id: str
    winner: Outcome | None = None  # None when the judge failed
    consistent: bool | None = None  # only set for order="both"
    verdicts: list[PairwiseVerdict] = Field(default_factory=list)
    error: str | None = None


class PairwiseSummary(BaseModel):
    """Counts and rates over a batch of comparisons.

    `win_rate_a` counts ties as half a win, the usual convention for
    preference win rates. `first_position_rate` is the share of non-tie
    verdicts that went to whichever response was shown first; 0.5 means no
    position bias. `consistency` is the share of order="both" items whose two
    verdicts agreed.
    """

    n: int
    n_errors: int
    wins_a: int
    wins_b: int
    ties: int
    win_rate_a: float | None
    consistency: float | None
    first_position_rate: float | None
    n_verdicts: int


def _coin(seed: int, sample_id: str) -> bool:
    """Deterministic per-sample coin flip, independent of batch order and of PYTHONHASHSEED."""
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode()).digest()
    return digest[0] & 1 == 1


class PairwiseJudge:
    """Compares two responses to the same input; `order` decides how position bias is handled."""

    def __init__(
        self,
        model: str | ModelClient,
        rubric: str | Rubric | dict[str, Any] = "helpfulness",
        *,
        order: Order = "both",
        seed: int = 0,
        params: GenerationParams | dict[str, Any] | None = None,
        max_repairs: int = 1,
        concurrency: int = 4,
        cache: str | Path | None = None,
        **client_kwargs: Any,
    ) -> None:
        if order not in ("both", "random", "fixed"):
            raise ValueError(f"order must be 'both', 'random' or 'fixed', got {order!r}")
        if isinstance(concurrency, bool) or not isinstance(concurrency, int) or concurrency < 1:
            raise ValueError(f"concurrency must be a positive integer, got {concurrency!r}")
        self.rubric = get_rubric(rubric)
        if isinstance(params, dict):
            params = GenerationParams(**params)
        self.client = resolve_judge_client(model, cache=cache, **client_kwargs)
        self.caller = JudgeCaller(self.client, params, max_repairs=max_repairs)
        self.order = order
        self.seed = seed
        self.concurrency = concurrency

    def _orders(self, item: PairwiseItem) -> list[Side]:
        if self.order == "both":
            return ["a", "b"]
        if self.order == "fixed":
            return ["a"]
        return ["b" if _coin(self.seed, item.sample_id) else "a"]

    def _ask(self, item: PairwiseItem, first: Side) -> PairwiseVerdict:
        shown_a, shown_b = (item.a, item.b) if first == "a" else (item.b, item.a)
        prompt = pairwise_prompt(self.rubric, item.input, shown_a, shown_b, item.references, item.context)
        reply, call = self.caller.ask(prompt, PairwiseReply)
        if reply.winner == "tie":
            winner: Outcome = "tie"
        else:
            # map the displayed label back to the caller's side
            shown_first = reply.winner == "A"
            winner = first if shown_first else ("b" if first == "a" else "a")
        return PairwiseVerdict(first=first, winner=winner, reasoning=reply.reasoning,
                               repairs=call.repairs, cached=call.cached)

    def compare(self, item: PairwiseItem) -> PairwiseResult:
        """Judge one pair. Judge failures are returned in `result.error`, not raised."""
        verdicts: list[PairwiseVerdict] = []
        try:
            for first in self._orders(item):
                verdicts.append(self._ask(item, first))
        except JudgeError as e:
            return PairwiseResult(sample_id=item.sample_id, verdicts=verdicts, error=str(e))
        if len(verdicts) == 1:
            return PairwiseResult(sample_id=item.sample_id, winner=verdicts[0].winner, verdicts=verdicts)
        agree = verdicts[0].winner == verdicts[1].winner
        # Conservative rule (as in MT-Bench): a preference that flips with the order is not a preference.
        return PairwiseResult(sample_id=item.sample_id, winner=verdicts[0].winner if agree else "tie",
                              consistent=agree, verdicts=verdicts)

    def compare_batch(self, items: Sequence[PairwiseItem]) -> list[PairwiseResult]:
        workers = self.concurrency
        if self.client.max_concurrency is not None:
            workers = min(workers, self.client.max_concurrency)
        return parallel_map(self.compare, list(items), workers, name="llmeval-pairwise")


def summarize(results: Sequence[PairwiseResult]) -> PairwiseSummary:
    """Win, loss and tie counts, win rate and order consistency over pairwise results that didn't error."""
    ok = [r for r in results if r.error is None]
    wins_a = sum(r.winner == "a" for r in ok)
    wins_b = sum(r.winner == "b" for r in ok)
    ties = sum(r.winner == "tie" for r in ok)
    both = [r for r in ok if r.consistent is not None]
    picks = [v.picked_first for r in ok for v in r.verdicts if v.picked_first is not None]
    return PairwiseSummary(
        n=len(results),
        n_errors=len(results) - len(ok),
        wins_a=wins_a,
        wins_b=wins_b,
        ties=ties,
        win_rate_a=(wins_a + 0.5 * ties) / len(ok) if ok else None,
        consistency=sum(bool(r.consistent) for r in both) / len(both) if both else None,
        first_position_rate=sum(picks) / len(picks) if picks else None,
        n_verdicts=sum(len(r.verdicts) for r in ok),
    )


def pair_runs(run_a: RunResult, run_b: RunResult, samples: Sequence[Sample] | None = None) -> list[PairwiseItem]:
    """Line up two runs on their shared sample ids, skipping samples where either run errored.

    `samples` supplies retrieved context, which runs don't store; references
    come from the runs themselves. Raises if the runs share no samples or
    disagree on a sample's input, since then they are not the same eval.
    """
    by_id_b = {s.sample_id: s for s in run_b.samples}
    context = {s.id: tuple(s.context) for s in samples} if samples is not None else {}
    items: list[PairwiseItem] = []
    skipped = 0
    shared = 0
    for sa in run_a.samples:
        sb = by_id_b.get(sa.sample_id)
        if sb is None:
            continue
        shared += 1
        if sa.input != sb.input:
            raise ValueError(f"sample {sa.sample_id!r} has a different input in the two runs")
        if sa.error or sb.error:
            skipped += 1
            continue
        items.append(PairwiseItem(sample_id=sa.sample_id, input=sa.input, a=sa.output, b=sb.output,
                                  references=tuple(sa.references), context=context.get(sa.sample_id, ())))
    if shared == 0:
        raise ValueError("the two runs have no sample ids in common")
    if skipped:
        log.warning("skipped %d of %d shared samples because one of the runs errored on them", skipped, shared)
    return items
