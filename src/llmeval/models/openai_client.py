"""OpenAI chat completions client. Also works with any OpenAI-compatible server
(vLLM, Ollama, llama.cpp server, LM Studio) by changing `base_url`."""

from __future__ import annotations

from typing import Any

import httpx

from ._http import DEFAULT_TIMEOUT, make_http_client, post_json, require_key
from .base import Completion, GenerationParams, ModelClient
from .errors import ResponseError

OPENAI_BASE_URL = "https://api.openai.com/v1"


class OpenAIClient(ModelClient):
    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str = OPENAI_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        system_prompt: str | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        # Local OpenAI-compatible servers usually don't check the key, so only require one for openai.com.
        key = require_key(api_key, "OPENAI_API_KEY") if base_url == OPENAI_BASE_URL else (api_key or "unused")
        self.model = model
        self.name = f"openai:{model}" if base_url == OPENAI_BASE_URL else f"openai-compat:{model}"
        self.system_prompt = system_prompt
        self._http = make_http_client(base_url, {"Authorization": f"Bearer {key}"}, timeout, transport)

    def build_payload(self, prompt: str, params: GenerationParams) -> dict[str, Any]:
        messages = [{"role": "user", "content": prompt}]
        if self.system_prompt:
            messages.insert(0, {"role": "system", "content": self.system_prompt})
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": params.temperature,
            "top_p": params.top_p,
            # max_tokens rather than max_completion_tokens: compatible servers widely accept it.
            "max_tokens": params.max_tokens,
        }
        if params.stop:
            payload["stop"] = list(params.stop)
        if params.seed is not None:
            payload["seed"] = params.seed
        return payload

    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion:
        params = params or GenerationParams()
        body = post_json(self._http, "/chat/completions", self.build_payload(prompt, params))
        try:
            choice = body["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as e:
            raise ResponseError(f"unexpected response shape: {str(body)[:200]}") from e
        usage = body.get("usage") or {}
        return Completion(
            text=text,
            input_tokens=int(usage.get("prompt_tokens", 0)),
            output_tokens=int(usage.get("completion_tokens", 0)),
            finish_reason=choice.get("finish_reason"),
        )

    def close(self) -> None:
        self._http.close()
