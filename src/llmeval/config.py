"""Run configs: one YAML file describes a whole evaluation run.

    name: capitals-gpt4o-mini
    model:
      spec: openai:gpt-4o-mini
      cache: ../.cache/llm.sqlite
    dataset:
      path: ../data/samples/capitals.jsonl
      limit: 200
      shuffle: true          # seeded random subset instead of the first 200
    metrics:
      - exact_match
      - f1
      - name: embedding_similarity
        as: emb_hashing
        params: {embedder: hashing}
    template: "Answer in a few words.\\nQ: {input}\\nA:"
    params: {temperature: 0.0, max_tokens: 32}
    seed: 13
    concurrency: 8           # model calls in flight at once

Under `model`, `rate_limit: {requests_per_minute: 500, tokens_per_minute: 200000}`
throttles real calls, and `pricing: {input_per_mtok: 0.15, output_per_mtok: 0.6}`
adds dollar costs to the run stats.

Paths in the file (dataset, template file, cache) are resolved relative to the
config file, so a config means the same thing whatever directory you run it
from. `output_dir` is the exception: it is relative to where you run the
command, because that is where people expect `runs/` to appear.

Values can be overridden from the command line with dotted keys
(`--set params.temperature=0.7 --set metrics.0.params.embedder=hashing`).
The value is parsed as YAML, so numbers, booleans and lists work.
"""

from __future__ import annotations

import string
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .manifest import canonical_hash
from .models import ConfigError as ModelConfigError
from .models import GenerationParams, RateLimit, RetryPolicy, parse_spec
from .usage import Pricing

TEMPLATE_FIELDS = frozenset({"input", "context"})
# Keys that hold credentials. Keys come from environment variables only, so a
# config file can be committed and shared without leaking anything.
_SECRET_KEY_PARTS = ("api_key", "apikey", "token", "secret", "password")
# Metric params that change speed or storage but not scores; left out of the config hash.
_NON_SCORING_METRIC_PARAMS = ("cache", "concurrency", "rate_limit")


class RunConfigError(ValueError):
    """The config file is missing, unreadable or invalid."""


def _reject_secrets(v: dict[str, Any]) -> dict[str, Any]:
    """Refuse top-level keys that look like credentials (api_key, token, ...)."""
    leaked = [k for k in v if any(part in str(k).lower().replace("-", "_") for part in _SECRET_KEY_PARTS)]
    if leaked:
        raise ValueError(
            f"credentials don't belong in a config file (found {leaked}); "
            "set OPENAI_API_KEY / ANTHROPIC_API_KEY in the environment instead"
        )
    return v


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    spec: str
    kwargs: dict[str, Any] = Field(default_factory=dict)  # passed to the backend client, e.g. base_url
    cache: Path | None = None
    cache_sampled: bool = False
    retry: RetryPolicy | None = Field(default_factory=RetryPolicy)  # null disables retries
    rate_limit: RateLimit | None = None
    pricing: Pricing | None = None  # USD per million tokens; there is no built-in price table

    @field_validator("spec")
    @classmethod
    def _valid_spec(cls, v: str) -> str:
        try:
            parse_spec(v)
        except ModelConfigError as e:
            raise ValueError(str(e)) from None
        return v

    @field_validator("kwargs")
    @classmethod
    def _no_secrets(cls, v: dict[str, Any]) -> dict[str, Any]:
        return _reject_secrets(v)


class DatasetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path
    name: str | None = None
    limit: int | None = Field(None, gt=0)
    shuffle: bool = False  # with limit: take a seeded random subset instead of the first N rows

    @property
    def display_name(self) -> str:
        return self.name or self.path.stem


class MetricConfig(BaseModel):
    """One metric. `as` renames the result column, so one metric can appear twice with different params."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str
    alias: str | None = Field(None, alias="as")
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("params")
    @classmethod
    def _no_secrets(cls, v: dict[str, Any]) -> dict[str, Any]:
        # judge metrics take client kwargs, so the same rule as model.kwargs applies here
        return _reject_secrets(v)

    @property
    def result_name(self) -> str:
        return self.alias or self.name


class RunConfig(BaseModel):
    """One evaluation run as written in YAML: model, dataset, metrics, prompt and seed. See the module docstring."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$", max_length=80)
    description: str = ""
    model: ModelConfig
    dataset: DatasetConfig
    metrics: list[MetricConfig] = Field(min_length=1)
    template: str = "{input}"
    template_file: Path | None = None
    params: GenerationParams = Field(default_factory=GenerationParams)
    seed: int = 0  # harness randomness (subset selection, bootstrap); params.seed is the provider's sampling seed
    output_dir: Path = Path("runs")
    concurrency: int = Field(1, ge=1, le=256)

    @field_validator("metrics", mode="before")
    @classmethod
    def _expand_metric_shorthand(cls, v: Any) -> Any:
        if isinstance(v, list):
            return [{"name": m} if isinstance(m, str) else m for m in v]
        return v

    @field_validator("metrics")
    @classmethod
    def _unique_result_names(cls, v: list[MetricConfig]) -> list[MetricConfig]:
        names = [m.result_name for m in v]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise ValueError(f"duplicate metric result names {dupes}; give one of them a different `as:`")
        return v

    @field_validator("template")
    @classmethod
    def _valid_template(cls, v: str) -> str:
        check_template(v)
        return v

    @model_validator(mode="before")
    @classmethod
    def _template_source(cls, data: Any) -> Any:
        # Checked on the raw input only: after loading, `template` holds the file's text on purpose.
        if isinstance(data, dict) and data.get("template_file") is not None and "template" in data:
            raise ValueError("set either template or template_file, not both")
        return data

    def config_hash(self) -> str:
        """Hash of everything that can change the scores.

        Leaves out the run name and description, where things are stored
        (output_dir, cache path), settings that change speed or cost but not
        outputs (concurrency, rate limit, pricing), and the dataset path: the dataset is identified by its
        content hash in the run manifest instead, so moving a file does not
        change the hash and editing it does. The template file path is also
        left out because its text is already in `template`. Judge metrics'
        `cache`, `concurrency` and `rate_limit` params are left out for the
        same reasons as the model's.
        """
        data = self.model_dump(
            mode="json",
            exclude={"name": True, "output_dir": True, "description": True, "template_file": True,
                     "concurrency": True, "model": {"cache", "rate_limit", "pricing"}, "dataset": {"path"}},
        )
        # Same rule for metrics that call a model (judges): where they cache and how fast they go don't matter.
        for metric in data["metrics"]:
            for key in _NON_SCORING_METRIC_PARAMS:
                metric["params"].pop(key, None)
        return canonical_hash(data)


def check_template(template: str) -> None:
    """Reject templates that would fail or silently misbehave at format time."""
    try:
        fields = [f for _, f, _, _ in string.Formatter().parse(template) if f is not None]
    except ValueError as e:  # unbalanced braces
        raise ValueError(f"bad template: {e}. Write literal braces as {{{{ and }}}}") from None
    unknown = sorted({f for f in fields if f not in TEMPLATE_FIELDS})
    if unknown:
        raise ValueError(f"template uses unknown fields {unknown}; available: {sorted(TEMPLATE_FIELDS)}")
    if "input" not in fields:
        raise ValueError("template never uses {input}, so every sample would get the same prompt")


def apply_overrides(raw: dict[str, Any], overrides: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Apply `a.b.c=value` overrides in place. Values are parsed as YAML; list items are addressed by index."""
    for item in overrides:
        key, sep, value_text = item.partition("=")
        if not sep or not key.strip():
            raise RunConfigError(f"override {item!r} must look like key.path=value")
        parts = key.strip().split(".")
        value = _parse_override_value(item, value_text)
        node: Any = raw
        for depth, part in enumerate(parts):
            last = depth == len(parts) - 1
            here = ".".join(parts[: depth + 1])
            if isinstance(node, list):
                if not part.isdigit() or int(part) >= len(node):
                    raise RunConfigError(f"override {item!r}: {here} is not a valid index (list has {len(node)} items)")
                idx = int(part)
                if last:
                    node[idx] = value
                else:
                    if isinstance(node[idx], str):  # metric shorthand "f1" -> {"name": "f1"} so it can take params
                        node[idx] = {"name": node[idx]}
                    node = node[idx]
            elif isinstance(node, dict):
                if last:
                    node[part] = value
                else:
                    node = node.setdefault(part, {})
            else:
                raise RunConfigError(f"override {item!r}: {'.'.join(parts[:depth])} is a value, not a section")
    return raw


def _parse_override_value(item: str, text: str) -> Any:
    """Parse as YAML so `0.7`, `true` and `[a, b]` get their types.

    Plain text that merely contains YAML syntax stays a string: `Q: {input}`
    would otherwise become the mapping {"Q": {"input": None}}. Mappings and
    lists have to be written in flow style ({...} or [...]) to count.
    """
    stripped = text.strip()
    if not stripped:
        return ""
    try:
        value = yaml.safe_load(stripped)
    except yaml.YAMLError as e:
        if stripped[0] in "[{":
            raise RunConfigError(f"override {item!r}: value is not valid YAML: {e}") from None
        return text
    if isinstance(value, (dict, list)) and stripped[0] not in "[{":
        return text
    return value


def _format_validation_error(e: ValidationError) -> str:
    lines = []
    for err in e.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        lines.append(f"  {loc}: {err['msg']}")
    return "\n".join(lines)


def parse_config(raw: dict[str, Any], base_dir: Path) -> RunConfig:
    """Validate a raw mapping and resolve file paths against `base_dir`."""
    try:
        cfg = RunConfig.model_validate(raw)
    except ValidationError as e:
        raise RunConfigError(f"invalid config:\n{_format_validation_error(e)}") from None

    def resolve(p: Path) -> Path:
        return p if p.is_absolute() else (base_dir / p).resolve()

    cfg.dataset.path = resolve(cfg.dataset.path)
    if cfg.model.cache is not None:
        cfg.model.cache = resolve(cfg.model.cache)
    if cfg.template_file is not None:
        cfg.template_file = resolve(cfg.template_file)
        try:
            text = cfg.template_file.read_text(encoding="utf-8")
        except OSError as e:
            raise RunConfigError(f"cannot read template_file {cfg.template_file}: {e}") from None
        try:
            check_template(text)
        except ValueError as e:
            raise RunConfigError(f"template_file {cfg.template_file}: {e}") from None
        cfg.template = text
    if not cfg.dataset.path.is_file():
        raise RunConfigError(f"dataset not found: {cfg.dataset.path}")
    return cfg


def load_config(path: str | Path, overrides: list[str] | tuple[str, ...] = ()) -> RunConfig:
    """Read a YAML run config, apply overrides, validate it and resolve its paths."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        raise RunConfigError(f"cannot read config {path}: {e}") from None
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise RunConfigError(f"{path} is not valid YAML: {e}") from None
    if not isinstance(raw, dict):
        raise RunConfigError(f"{path} must contain a mapping at the top level, got {type(raw).__name__}")
    apply_overrides(raw, overrides)
    return parse_config(raw, path.parent.resolve())
