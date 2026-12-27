"""Build a ready-to-use client from a short spec string like "openai:gpt-4o-mini".

The wrappers stack as Cached(Retrying(RateLimited(backend))): a cache hit
never touches the retry loop, the rate limiter or the network; only real
calls are retried; and every attempt, retries included, waits for the limiter
because every attempt counts against the provider's limits.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import EchoClient, MockClient, ModelClient
from .cache import CachedClient, DiskCache
from .errors import ConfigError
from .ratelimit import RateLimit, RateLimitedClient, RateLimiter
from .retry import RetryingClient, RetryPolicy

# "external" names a system whose outputs are produced outside the harness (an agent, a model run on
# another machine); it has no client, and its outputs are scored with `llmeval score`.
PROVIDERS = ("openai", "openai-compat", "anthropic", "hf", "echo", "mock", "sim", "external")
# Providers that never touch the network, so retrying them is pointless.
_LOCAL_PROVIDERS = ("hf", "echo", "mock", "sim")
DEFAULT_RETRY = RetryPolicy()


def parse_spec(spec: str) -> tuple[str, str]:
    """Split "provider:model" into its parts. The model part may itself contain ':' or '/'."""
    provider, sep, model = spec.partition(":")
    provider = provider.strip().lower()
    model = model.strip()
    if provider not in PROVIDERS:
        raise ConfigError(f"unknown provider {provider!r} in {spec!r}; expected one of {PROVIDERS}")
    if provider not in ("echo", "mock") and not (sep and model):
        raise ConfigError(f"spec {spec!r} is missing a model name, e.g. '{provider}:<model>'")
    return provider, model


def _backend(provider: str, model: str, kwargs: dict[str, Any]) -> ModelClient:
    if provider == "external":
        raise ConfigError(f"external:{model} has no client: its outputs are made outside llmeval; "
                          "score them with `llmeval score CONFIG --predictions FILE` or score_outputs()")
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
    if provider == "mock":
        # Offline client for tests, demos and CI: answers={prompt: text}, default=text
        return MockClient(name=f"mock:{model}" if model else "mock", **kwargs)
    if provider == "sim":
        # Simulated models with a tunable error rate, for regression-gate tests: sim:arithmetic
        if model != "arithmetic":
            raise ConfigError(f"unknown simulated model {model!r}; available: 'arithmetic'")
        from .simulated import ArithmeticClient
        return ArithmeticClient(**kwargs)
    return EchoClient()


def make_client(
    spec: str,
    *,
    cache_path: str | Path | None = None,
    retry: RetryPolicy | None = DEFAULT_RETRY,
    cache_sampled: bool = False,
    rate_limit: RateLimit | None = None,
    **client_kwargs: Any,
) -> ModelClient:
    """Create a client. Pass retry=None to disable retries, cache_path=None to disable caching.

    `rate_limit` throttles real calls (not cache hits) to stay under provider RPM/TPM limits.
    """
    provider, model = parse_spec(spec)
    client = _backend(provider, model, client_kwargs)
    if rate_limit is not None:
        client = RateLimitedClient(client, RateLimiter(rate_limit))
    # Local models fail for non-transient reasons (OOM, bad weights), so retrying them is pointless.
    if retry is not None and provider not in _LOCAL_PROVIDERS:
        client = RetryingClient(client, retry)
    if cache_path is not None:
        client = CachedClient(client, DiskCache(cache_path), cache_sampled=cache_sampled)
    return client
