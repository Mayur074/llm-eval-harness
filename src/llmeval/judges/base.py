"""Calling a judge model and getting a validated reply back, with bounded repair.

`JudgeCaller.ask` sends a prompt, parses the reply against a pydantic schema,
and runs an optional semantic check (a score inside the rubric's scale, say).
If either fails, it sends one repair prompt: the original prompt, the bad
reply, and what was wrong with it. Most format slips are fixed by one
repair; a judge that fails twice is reported as a failure rather than retried
forever, because a model that can't follow the format usually can't follow
the rubric either.

Network errors are not handled here. Judges are ordinary `ModelClient`s, so
retries, caching and rate limiting come from the same wrappers the model
under test uses (see `models/factory.py`).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, Field

from ..models import GenerationParams, ModelClient, RateLimit, RetryPolicy, make_client
from .parsing import JudgeParseError, parse_reply
from .prompts import repair_prompt

log = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)

# Greedy decoding so the same prompt gives the same verdict (and can be cached).
DEFAULT_JUDGE_PARAMS = GenerationParams(temperature=0.0, max_tokens=512)


class JudgeError(Exception):
    """A judge call failed: the model errored, or its reply stayed invalid after repair."""

    def __init__(self, message: str, *, replies: list[str] | None = None) -> None:
        super().__init__(message)
        self.replies = replies or []


class JudgeCall(BaseModel):
    """Bookkeeping for one judged item: what the judge said and what it cost."""

    replies: list[str] = Field(default_factory=list)
    repairs: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False


def resolve_judge_client(model: str | ModelClient, *, cache: str | Path | None = None,
                         **client_kwargs: Any) -> ModelClient:
    """A ModelClient as-is, or build one from a spec like "openai:gpt-4o-mini"."""
    if isinstance(model, ModelClient):
        if cache is not None or client_kwargs:
            raise TypeError("cache and client kwargs only apply when the judge model is given as a spec string")
        return model
    if isinstance(model, str):
        # From a YAML config these arrive as plain dicts.
        if isinstance(client_kwargs.get("rate_limit"), dict):
            client_kwargs["rate_limit"] = RateLimit(**client_kwargs["rate_limit"])
        if isinstance(client_kwargs.get("retry"), dict):
            client_kwargs["retry"] = RetryPolicy(**client_kwargs["retry"])
        return make_client(model, cache_path=cache, **client_kwargs)
    raise TypeError(f"judge model must be a spec string or a ModelClient, got {type(model).__name__}")


class JudgeCaller:
    """Asks a judge model, validates the reply against a schema, and sends one repair prompt on failure."""

    def __init__(self, client: ModelClient, params: GenerationParams | None = None, max_repairs: int = 1) -> None:
        if max_repairs < 0:
            raise ValueError(f"max_repairs must be >= 0, got {max_repairs}")
        self.client = client
        self.params = params or DEFAULT_JUDGE_PARAMS
        self.max_repairs = max_repairs

    def ask(self, prompt: str, schema: type[M], check: Callable[[M], None] | None = None) -> tuple[M, JudgeCall]:
        """Return the parsed reply and the call record, or raise JudgeError.

        `check` raises JudgeParseError (or ValueError) for replies that parse
        but make no sense, such as a score outside the scale; those get the
        same repair treatment as malformed JSON.
        """
        call = JudgeCall(cached=True)
        current = prompt
        for attempt in range(self.max_repairs + 1):
            try:
                completion = self.client.complete(current, self.params)
            except Exception as e:
                raise JudgeError(f"judge {self.client.name} failed: {type(e).__name__}: {e}",
                                 replies=call.replies) from e
            call.replies.append(completion.text)
            call.input_tokens += completion.input_tokens
            call.output_tokens += completion.output_tokens
            call.cached = call.cached and completion.cached
            try:
                parsed = parse_reply(completion.text, schema)
                if check is not None:
                    check(parsed)
            except ValueError as e:  # JudgeParseError is a ValueError
                if attempt == self.max_repairs:
                    raise JudgeError(f"judge {self.client.name} gave no valid reply after "
                                     f"{attempt + 1} attempt(s): {e}", replies=call.replies) from None
                log.debug("judge reply invalid (%s); sending repair prompt", e)
                current = repair_prompt(prompt, completion.text, str(e))
                call.repairs += 1
                continue
            return parsed, call
        raise AssertionError("unreachable")  # pragma: no cover


__all__ = [
    "DEFAULT_JUDGE_PARAMS",
    "JudgeCall",
    "JudgeCaller",
    "JudgeError",
    "JudgeParseError",
    "resolve_judge_client",
]
