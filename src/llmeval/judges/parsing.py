"""Pull a JSON object out of a judge's reply and validate it against a schema.

Judges are asked for "only a JSON object", and capable models mostly comply,
but real replies still arrive wrapped in ```json fences, preceded by a
sentence of prose, with a trailing comma, or with curly quotes pasted in by
a chat template. `extract_json` handles those cases without guessing at
anything that would change meaning. Whatever it can't fix becomes a
`JudgeParseError` whose message is written to be sent back to the judge in a
repair prompt (see `JudgeCaller`).
"""

from __future__ import annotations

import json
import re
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

M = TypeVar("M", bound=BaseModel)

_FENCE = re.compile(r"```(?:json|JSON)?\s*\n?(.*?)```", re.DOTALL)
_SMART_QUOTES = str.maketrans({"\u201c": '"', "\u201d": '"', "\u201e": '"'})


class JudgeParseError(ValueError):
    """The judge's reply could not be turned into a valid verdict."""


def _balanced_objects(text: str) -> list[str]:
    """Every top-level {...} span in `text`, tracking strings so braces inside them don't count."""
    spans: list[str] = []
    depth = 0
    start = -1
    in_str = False
    escaped = False
    for i, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = depth > 0  # quotes in prose outside any object are not JSON strings
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth > 0:
            depth -= 1
            if depth == 0:
                spans.append(text[start : i + 1])
    return spans


def _strip_trailing_commas(text: str) -> str:
    """Drop commas that directly precede } or ], but only outside JSON strings."""
    out: list[str] = []
    in_str = False
    escaped = False
    for i, ch in enumerate(text):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == ",":
            rest = text[i + 1 :].lstrip()
            if rest[:1] in ("}", "]"):
                continue
        out.append(ch)
    return "".join(out)


def _loads_lenient(candidate: str) -> Any:
    """json.loads, then two fallbacks that only fire when strict parsing fails.

    1. Remove trailing commas (outside strings), which never changes a value.
    2. Also turn typographic double quotes into straight ones. This one can
       change a value (a curly quote inside the reasoning becomes a straight
       one), which is why it is tried last, and only on text that was not
       valid JSON to begin with.
    """
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as e:
        first_error = e
    for fixed in (_strip_trailing_commas(candidate), _strip_trailing_commas(candidate.translate(_SMART_QUOTES))):
        try:
            return json.loads(fixed)
        except json.JSONDecodeError:
            continue
    raise first_error


def extract_json(text: str) -> dict[str, Any]:
    """Return the first JSON object found in `text`.

    Tries, in order: the whole reply, the contents of each ``` fence, then
    each balanced {...} span. If the reply holds several objects, the first
    one that parses wins, which matches how people read "my answer is {...}".
    """
    if not text or not text.strip():
        raise JudgeParseError("the reply was empty; reply with a single JSON object")
    stripped = text.strip()
    candidates = [stripped] if stripped.startswith("{") else []
    candidates += [m.group(1).strip() for m in _FENCE.finditer(text)]
    candidates += _balanced_objects(text)
    last_error: Exception | None = None
    for cand in candidates:
        try:
            value = _loads_lenient(cand)
        except json.JSONDecodeError as e:
            last_error = e
            continue
        if isinstance(value, dict):
            return value
    if last_error is None:
        raise JudgeParseError("no JSON object found in the reply; reply with a single JSON object")
    raise JudgeParseError(f"the reply is not valid JSON ({last_error.msg} at position {last_error.pos})")


def parse_reply(text: str, schema: type[M]) -> M:
    """Extract a JSON object from `text` and validate it as `schema`."""
    data = extract_json(text)
    try:
        return schema.model_validate(data)
    except ValidationError as e:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'object'}: {err['msg']}" for err in e.errors()
        )
        raise JudgeParseError(f"the JSON does not match the required fields ({problems})") from None
