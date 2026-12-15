"""Build a ready-to-use client from a short spec string like "openai:gpt-4o-mini".

The wrappers stack as Cached(Retrying(backend)): a cache hit never touches the
retry loop or the network, and only real calls are retried.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import EchoClient, ModelClient
from .cache import CachedClient, DiskCache
from .errors import ConfigError
from .retry import RetryingClient, RetryPolicy

PROVIDERS = ("openai", "openai-compat", "anthropic", "hf", "echo")
DEFAULT_RETRY = RetryPolicy()


def parse_spec(spec: str) -> tuple[str, str]:
    """Split "provider:model" into its parts. The model part may itself contain ':' or '/'."""
    provider, sep, model = spec.partition(":")
    provider = provider.strip().lower()
    model = model.strip()
    if provider not in PROVIDERS:
        raise ConfigError(f"unknown provider {provider!r} in {spec!r}; expected one of {PROVIDERS}")
    if provider != "echo" and not (sep and model):
        raise ConfigError(f"spec {spec!r} is missing a model name, e.g. '{provider}:<model>'")
    return provider, model


def _backend(provider: str, model: str, kwargs: dict[str, Any]) -> ModelClient:
    if provider == "openai":
        from .openai_client import OpenAIClient
        return OpenAIClient(model, **kwargs)
    if provider == "openai-compat":
        from .openai_client import OpenAIClient
        if "base_url" not in kwargs:
            raise ConfigError("openai-compat needs base_url=, e.g. http://localhost:8000/v1")
        return OpenAIClient(model, **kwargs)
    if provider == "anthropic":
        from .anthropic_client import AnthropicClient
        return AnthropicClient(model, **kwargs)
    if provider == "hf":
        from .hf_client import HuggingFaceClient
        return HuggingFaceClient(model, **kwargs)
    return EchoClient()


def make_client(
    spec: str,
    *,
    cache_path: str | Path | None = None,
    retry: RetryPolicy | None = DEFAULT_RETRY,
    cache_sampled: bool = False,
    **client_kwargs: Any,
) -> ModelClient:
    """Create a client. Pass retry=None to disable retries, cache_path=None to disable caching."""
    provider, model = parse_spec(spec)
    client = _backend(provider, model, client_kwargs)
    # Local models fail for non-transient reasons (OOM, bad weights), so retrying them is pointless.
    if retry is not None and provider not in ("hf", "echo"):
        client = RetryingClient(client, retry)
    if cache_path is not None:
        client = CachedClient(client, DiskCache(cache_path), cache_sampled=cache_sampled)
    return client
