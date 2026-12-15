"""Shared HTTP plumbing for the API clients.

The API clients talk to the REST endpoints with httpx instead of the vendor
SDKs. That keeps the dependency list to one package, makes error mapping
explicit (we decide what is retryable, not the SDK's hidden retry loop), and
lets tests swap in httpx.MockTransport so nothing touches the network.
"""

from __future__ import annotations

import json
import os
from typing import Any

import httpx

from .errors import (
    ConfigError,
    ModelConnectionError,
    ModelTimeoutError,
    ResponseError,
    error_from_status,
    parse_retry_after,
)

DEFAULT_TIMEOUT = 60.0


def require_key(api_key: str | None, env_var: str) -> str:
    key = api_key or os.environ.get(env_var)
    if not key:
        raise ConfigError(f"no API key: pass api_key= or set the {env_var} environment variable")
    return key


def make_http_client(base_url: str, headers: dict[str, str], timeout: float,
                     transport: httpx.BaseTransport | None) -> httpx.Client:
    return httpx.Client(
        base_url=base_url,
        headers=headers,
        timeout=httpx.Timeout(timeout, connect=min(10.0, timeout)),
        transport=transport,
    )


def post_json(client: httpx.Client, path: str, payload: dict[str, Any]) -> dict[str, Any]:
    """POST and return the decoded JSON body, mapping every failure to a ModelError."""
    try:
        resp = client.post(path, json=payload)
    except httpx.TimeoutException as e:
        raise ModelTimeoutError(f"request timed out: {e}") from e
    except httpx.TransportError as e:
        raise ModelConnectionError(f"connection failed: {e}") from e

    if resp.status_code >= 400:
        raise error_from_status(
            resp.status_code,
            f"HTTP {resp.status_code}: {_error_message(resp)}",
            retry_after=parse_retry_after(dict(resp.headers)),
        )
    try:
        body = resp.json()
    except json.JSONDecodeError as e:
        raise ResponseError(f"response is not JSON: {resp.text[:200]!r}", status=resp.status_code) from e
    if not isinstance(body, dict):
        raise ResponseError(f"expected a JSON object, got {type(body).__name__}", status=resp.status_code)
    return body


def _error_message(resp: httpx.Response) -> str:
    """Pull the human-readable message out of an OpenAI- or Anthropic-style error body."""
    try:
        body = resp.json()
    except json.JSONDecodeError:
        return resp.text[:200] or resp.reason_phrase
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict) and err.get("message"):
        return str(err["message"])
    return str(body)[:200]
