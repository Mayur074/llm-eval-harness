"""Rubrics: what a judge scores and what each point on the scale means.

Anchored levels ("1 = contradicts the reference", "5 = fully correct") are
the main lever for judge consistency: a bare "rate 1 to 5" leaves the model
to invent its own scale, and that scale drifts between prompts and models.
Every level of a rubric's scale must have an anchor.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Rubric(BaseModel):
    """A judging criterion with an anchor description for every level of its scale (no level can be skipped)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    criterion: str = Field(min_length=1, description="What is being judged, phrased for the judge")
    scale_min: int = 1
    scale_max: int = 5
    levels: dict[int, str]
    uses_reference: bool = False
    uses_context: bool = False

    @model_validator(mode="after")
    def _check_scale(self) -> Rubric:
        if self.scale_max <= self.scale_min:
            raise ValueError(f"scale_max ({self.scale_max}) must be greater than scale_min ({self.scale_min})")
        expected = set(range(self.scale_min, self.scale_max + 1))
        if set(self.levels) != expected:
            missing = sorted(expected - set(self.levels))
            extra = sorted(set(self.levels) - expected)
            raise ValueError(f"levels must describe every score from {self.scale_min} to {self.scale_max}"
                             f" (missing {missing}, unexpected {extra})")
        if any(not text.strip() for text in self.levels.values()):
            raise ValueError("level descriptions must not be empty")
        return self

    def normalize(self, score: int) -> float:
        """Map a raw score onto [0, 1] so judges can sit next to other metrics."""
        if not self.scale_min <= score <= self.scale_max:
            raise ValueError(f"score {score} is outside the {self.scale_min} to {self.scale_max} scale")
        return (score - self.scale_min) / (self.scale_max - self.scale_min)

    def render_levels(self) -> str:
        return "\n".join(f"{k}: {self.levels[k]}" for k in sorted(self.levels))


CORRECTNESS = Rubric(
    name="correctness",
    criterion="Is the response factually correct and does it answer the question, judged against the reference answer?",
    levels={
        1: "Wrong: contradicts the reference or answers a different question.",
        2: "Mostly wrong: a small part matches the reference but the main answer is incorrect.",
        3: "Partly correct: the main answer is right but important details are missing or wrong.",
        4: "Correct with minor issues: matches the reference apart from small imprecision or harmless extra detail.",
        5: "Fully correct: says the same thing as the reference, possibly in different words.",
    },
    uses_reference=True,
)

HELPFULNESS = Rubric(
    name="helpfulness",
    criterion="How well does the response address what the user asked, in a clear and usable way?",
    levels={
        1: "Does not address the request, refuses without reason, or is incoherent.",
        2: "Touches on the request but is mostly unhelpful, vague or confusing.",
        3: "Addresses the request adequately but is incomplete or hard to use.",
        4: "Addresses the request well, with only small gaps in completeness or clarity.",
        5: "Fully addresses the request, clearly and directly, with nothing important missing.",
    },
)

FAITHFULNESS = Rubric(
    name="faithfulness",
    criterion="Is every claim in the response supported by the provided context? Ignore whether claims are true "
              "in the world; judge only support by the context.",
    levels={
        1: "The main claims are unsupported by or contradict the context.",
        2: "Several claims are unsupported or contradict the context.",
        3: "Some claims are supported, but at least one important claim is not.",
        4: "Nearly all claims are supported; at most a minor detail goes beyond the context.",
        5: "Every claim is directly supported by the context.",
    },
    uses_context=True,
)

BUILTIN_RUBRICS: dict[str, Rubric] = {r.name: r for r in (CORRECTNESS, HELPFULNESS, FAITHFULNESS)}


def get_rubric(spec: str | Rubric | dict[str, Any]) -> Rubric:
    """A built-in rubric by name, a Rubric, or a dict (as written in a YAML config)."""
    if isinstance(spec, Rubric):
        return spec
    if isinstance(spec, dict):
        # YAML keys of `levels` may arrive as strings ("1": ...); pydantic coerces them to int.
        return Rubric.model_validate(spec)
    if isinstance(spec, str):
        try:
            return BUILTIN_RUBRICS[spec]
        except KeyError:
            raise ValueError(f"unknown rubric {spec!r}; built-in rubrics: {sorted(BUILTIN_RUBRICS)}") from None
    raise TypeError(f"rubric must be a name, a dict or a Rubric, got {type(spec).__name__}")
