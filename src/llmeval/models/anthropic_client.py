"""Anthropic Messages API client."""

from __future__ import annotations

from typing import Any

import httpx

from ._http import DEFAULT_TIMEOUT, make_http_client, post_json, require_key
from .base import Completion, GenerationParams, ModelClient
from .errors import ConfigError, ResponseError

ANTHROPIC_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_VERSION = "2023-06-01"


class AnthropicClient(ModelClient):
    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = ANTHROPIC_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        system_prompt: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        key = require_key(api_key, "ANTHROPIC_API_KEY")
        self.model = model
        self.name = f"anthropic:{model}"
        self.system_prompt = system_prompt
        headers = {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION}
        self._http = make_http_client(base_url, headers, timeout, transport)

    def build_payload(self, prompt: str, params: GenerationParams) -> dict[str, Any]:
        if params.seed is not None:
            # The Messages API has no seed. Silently dropping it would make the cache treat
            # sampled outputs as reproducible, so refuse instead.
            raise ConfigError("the Anthropic API does not support seed; use temperature=0 for repeatable output")
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": params.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": params.temperature,
        }
        # Some newer models reject temperature and top_p together, so send top_p only when it matters.
        if params.top_p < 1.0:
            payload["top_p"] = params.top_p
        if params.stop:
            payload["stop_sequences"] = list(params.stop)
        if self.system_prompt:
            payload["system"] = self.system_prompt
        return payload

    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion:
        params = params or GenerationParams()
        body = post_json(self._http, "/v1/messages", self.build_payload(prompt, params))
        blocks = body.get("content")
        if not isinstance(blocks, list):
            raise ResponseError(f"unexpected response shape: {str(body)[:200]}")
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        usage = body.get("usage") or {}
        return Completion(
            text=text,
            input_tokens=int(usage.get("input_tokens", 0)),
            output_tokens=int(usage.get("output_tokens", 0)),
            finish_reason=body.get("stop_reason"),
        )

    def close(self) -> None:
        self._http.close()
