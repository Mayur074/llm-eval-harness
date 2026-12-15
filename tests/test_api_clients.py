"""OpenAI and Anthropic clients, tested against httpx.MockTransport (no network)."""

import json
import random

import httpx
import pytest

from llmeval.models import (
    AuthenticationError,
    BadRequestError,
    ConfigError,
    GenerationParams,
    ModelConnectionError,
    ModelTimeoutError,
    RateLimitError,
    ResponseError,
    RetryingClient,
    RetryPolicy,
    ServerError,
)
from llmeval.models.anthropic_client import AnthropicClient
from llmeval.models.openai_client import OpenAIClient


def openai_ok(text="Paris", prompt_tokens=12, completion_tokens=1, finish="stop"):
    return httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
    })


def anthropic_ok(blocks=None, stop_reason="end_turn"):
    return httpx.Response(200, json={
        "content": blocks if blocks is not None else [{"type": "text", "text": "Paris"}],
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 10, "output_tokens": 2},
    })


class Recorder:
    """A MockTransport handler that replays queued responses and records requests."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    @property
    def body(self):
        return json.loads(self.requests[-1].content)


def openai(handler, **kw):
    return OpenAIClient("gpt-test", api_key="sk-test", transport=httpx.MockTransport(handler), **kw)


def anthropic(handler, **kw):
    return AnthropicClient("claude-test", api_key="ak-test", transport=httpx.MockTransport(handler), **kw)


# --- OpenAI -------------------------------------------------------------------

def test_openai_request_and_response():
    rec = Recorder(openai_ok())
    c = openai(rec, system_prompt="Answer briefly.")
    out = c.complete("Capital of France?", GenerationParams(max_tokens=8))
    req = rec.requests[0]
    assert req.url == "https://api.openai.com/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sk-test"
    assert rec.body == {
        "model": "gpt-test",
        "messages": [{"role": "system", "content": "Answer briefly."},
                     {"role": "user", "content": "Capital of France?"}],
        "temperature": 0.0, "top_p": 1.0, "max_tokens": 8,
    }
    assert (out.text, out.input_tokens, out.output_tokens, out.finish_reason) == ("Paris", 12, 1, "stop")
    assert c.name == "openai:gpt-test"


def test_openai_optional_fields_only_when_set():
    rec = Recorder(openai_ok())
    openai(rec).complete("q", GenerationParams(stop=("\n", "Q:"), seed=3, temperature=0.7))
    assert rec.body["stop"] == ["\n", "Q:"]
    assert rec.body["seed"] == 3


def test_openai_null_content_becomes_empty_string():
    rec = Recorder(openai_ok(text=None, finish="content_filter"))
    out = openai(rec).complete("q")
    assert out.text == "" and out.finish_reason == "content_filter"


def test_openai_missing_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="OPENAI_API_KEY"):
        OpenAIClient("gpt-test")


def test_openai_key_from_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    rec = Recorder(openai_ok())
    OpenAIClient("gpt-test", transport=httpx.MockTransport(rec)).complete("q")
    assert rec.requests[0].headers["authorization"] == "Bearer sk-env"


def test_openai_compatible_server_needs_no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    rec = Recorder(openai_ok())
    c = OpenAIClient("qwen2.5:0.5b", base_url="http://localhost:11434/v1", transport=httpx.MockTransport(rec))
    c.complete("q")
    assert str(rec.requests[0].url) == "http://localhost:11434/v1/chat/completions"
    assert c.name == "openai-compat:qwen2.5:0.5b"


@pytest.mark.parametrize("response", [
    httpx.Response(200, json={"choices": []}),
    httpx.Response(200, json={"oops": True}),
    httpx.Response(200, json=[1, 2]),
    httpx.Response(200, text="<html>gateway</html>"),
])
def test_openai_malformed_responses(response):
    with pytest.raises(ResponseError):
        openai(Recorder(response)).complete("q")


@pytest.mark.parametrize("response,exc", [
    (httpx.Response(429, json={"error": {"message": "Rate limit reached"}}, headers={"retry-after": "2"}),
     RateLimitError),
    (httpx.Response(500, text="internal"), ServerError),
    (httpx.Response(503, json={"error": {"message": "overloaded"}}), ServerError),
    (httpx.Response(401, json={"error": {"message": "Incorrect API key"}}), AuthenticationError),
    (httpx.Response(400, json={"error": {"message": "max_tokens too large"}}), BadRequestError),
])
def test_openai_http_errors_are_mapped(response, exc):
    with pytest.raises(exc) as info:
        openai(Recorder(response)).complete("q")
    assert info.value.status == response.status_code


def test_error_message_and_retry_after_are_extracted():
    resp = httpx.Response(429, json={"error": {"message": "Rate limit reached"}}, headers={"retry-after": "2"})
    with pytest.raises(RateLimitError) as info:
        openai(Recorder(resp)).complete("q")
    assert "Rate limit reached" in str(info.value)
    assert info.value.retry_after == 2.0


@pytest.mark.parametrize("exc,expected", [
    (httpx.ReadTimeout("slow"), ModelTimeoutError),
    (httpx.ConnectTimeout("slow"), ModelTimeoutError),
    (httpx.ConnectError("refused"), ModelConnectionError),
    (httpx.RemoteProtocolError("reset"), ModelConnectionError),
])
def test_transport_failures_are_retryable(exc, expected):
    with pytest.raises(expected) as info:
        openai(Recorder(exc)).complete("q")
    assert info.value.retryable


def test_retry_wrapper_recovers_from_429_end_to_end():
    rec = Recorder(
        httpx.Response(429, json={"error": {"message": "slow"}}, headers={"retry-after-ms": "250"}),
        httpx.Response(502, text="bad gateway"),
        openai_ok("Tokyo"),
    )
    sleeps: list[float] = []
    client = RetryingClient(openai(rec), RetryPolicy(base_delay=0.01), sleep=sleeps.append, rng=random.Random(1))
    assert client.complete("Capital of Japan?").text == "Tokyo"
    assert len(rec.requests) == 3
    assert sleeps[0] >= 0.25


# --- Anthropic ----------------------------------------------------------------

def test_anthropic_request_and_response():
    rec = Recorder(anthropic_ok())
    c = anthropic(rec, system_prompt="Be terse.")
    out = c.complete("Capital of France?", GenerationParams(max_tokens=16, stop=("\n",)))
    req = rec.requests[0]
    assert req.url == "https://api.anthropic.com/v1/messages"
    assert req.headers["x-api-key"] == "ak-test"
    assert req.headers["anthropic-version"] == "2023-06-01"
    assert rec.body == {
        "model": "claude-test", "max_tokens": 16,
        "messages": [{"role": "user", "content": "Capital of France?"}],
        "temperature": 0.0, "stop_sequences": ["\n"], "system": "Be terse.",
    }
    assert (out.text, out.input_tokens, out.output_tokens, out.finish_reason) == ("Paris", 10, 2, "end_turn")


def test_anthropic_top_p_only_sent_when_below_one():
    rec = Recorder(anthropic_ok(), anthropic_ok())
    c = anthropic(rec)
    c.complete("q")
    assert "top_p" not in rec.body
    c.complete("q", GenerationParams(temperature=0.5, top_p=0.9))
    assert rec.body["top_p"] == 0.9


def test_anthropic_joins_text_blocks_and_skips_others():
    blocks = [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "Par"}, {"type": "text", "text": "is"}]
    assert anthropic(Recorder(anthropic_ok(blocks))).complete("q").text == "Paris"


def test_anthropic_rejects_seed_instead_of_silently_ignoring_it():
    rec = Recorder()
    with pytest.raises(ConfigError, match="seed"):
        anthropic(rec).complete("q", GenerationParams(temperature=0.7, seed=1))
    assert rec.requests == []  # failed before any network call


def test_anthropic_overloaded_529_is_retryable():
    resp = httpx.Response(529, json={"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})
    with pytest.raises(ServerError, match="Overloaded"):
        anthropic(Recorder(resp)).complete("q")


def test_anthropic_malformed_response():
    with pytest.raises(ResponseError):
        anthropic(Recorder(httpx.Response(200, json={"content": "not a list"}))).complete("q")


def test_anthropic_missing_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY"):
        AnthropicClient("claude-test")
