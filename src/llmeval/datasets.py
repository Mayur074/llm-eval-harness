"""Dataset loaders for JSONL and CSV files.

Expected fields per row:
    id          optional, defaults to the row number
    input       required (also accepts "question" or "prompt")
    reference   a single string, or "references" as a list (also accepts "answer"/"answers")
    context     optional list of passages (or a single string)
    metadata    optional object; its keys are merged into `metadata`
Anything else ends up in `metadata` too (a top-level key wins over the same key
inside a `metadata` object).
"""

from __future__ import annotations

import contextlib
import csv
import json
from pathlib import Path
from typing import Any

from .types import Sample

_INPUT_KEYS = ("input", "question", "prompt")
_REF_KEYS = ("references", "reference", "answers", "answer")


class DatasetError(ValueError):
    pass


def _as_list(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    if isinstance(value, str) and value.startswith("["):
        # CSV cells sometimes hold a JSON list
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return [str(v) for v in parsed]
        except json.JSONDecodeError:
            pass
    return [str(value)]


def _as_dict(value: Any, index: int) -> dict[str, Any]:
    """A row's `metadata` field: an object in JSONL, or a JSON object string in a CSV cell."""
    if value is None or value == "":
        return {}
    if isinstance(value, str):
        with contextlib.suppress(json.JSONDecodeError):
            value = json.loads(value)
    if not isinstance(value, dict):
        raise DatasetError(f"row {index}: 'metadata' must be an object, got {type(value).__name__}")
    return value


def row_to_sample(row: dict[str, Any], index: int) -> Sample:
    input_key = next((k for k in _INPUT_KEYS if k in row), None)
    if input_key is None:
        raise DatasetError(f"row {index} has no input field (expected one of {_INPUT_KEYS})")
    ref_key = next((k for k in _REF_KEYS if k in row), None)
    used = {"id", "context", "metadata", input_key} | ({ref_key} if ref_key else set())
    nested = _as_dict(row.get("metadata"), index)
    return Sample(
        id=str(row.get("id") or index),
        input=str(row[input_key]),
        references=_as_list(row.get(ref_key)) if ref_key else [],
        context=_as_list(row.get("context")),
        metadata={**nested, **{k: v for k, v in row.items() if k not in used}},
    )


def load_jsonl(path: str | Path) -> list[Sample]:
    samples = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise DatasetError(f"line {i + 1} is not valid JSON: {e}") from e
            samples.append(row_to_sample(row, i))
    return _check_unique_ids(samples)


def load_csv(path: str | Path) -> list[Sample]:
    with open(path, encoding="utf-8", newline="") as f:
        samples = [row_to_sample(row, i) for i, row in enumerate(csv.DictReader(f))]
    return _check_unique_ids(samples)


def load_dataset(path: str | Path) -> list[Sample]:
    """Load samples from a .jsonl/.json or .csv file (see the module docstring for the fields)."""
    suffix = Path(path).suffix.lower()
    if suffix in (".jsonl", ".json"):
        return load_jsonl(path)
    if suffix == ".csv":
        return load_csv(path)
    raise DatasetError(f"unsupported dataset format: {suffix}")


def _check_unique_ids(samples: list[Sample]) -> list[Sample]:
    seen: set[str] = set()
    for s in samples:
        if s.id in seen:
            raise DatasetError(f"duplicate sample id: {s.id}")
        seen.add(s.id)
    return samples
