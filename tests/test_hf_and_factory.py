import sys

import pytest

from llmeval.models import (
    CachedClient,
    ConfigError,
    EchoClient,
    GenerationParams,
    MockClient,
    RetryingClient,
    make_client,
    parse_spec,
)
from llmeval.models.hf_client import HuggingFaceClient, generate_kwargs, truncate_at_stop

# --- HF helpers -----------------------------------------------------------------

def test_greedy_generate_kwargs_has_no_sampling_knobs():
    kw = generate_kwargs(GenerationParams(max_tokens=32), pad_token_id=0)
    assert kw == {"max_new_tokens": 32, "pad_token_id": 0, "do_sample": False}


def test_sampling_generate_kwargs():
    kw = generate_kwargs(GenerationParams(temperature=0.7, top_p=0.9), pad_token_id=None)
    assert kw["do_sample"] is True and kw["temperature"] == 0.7 and kw["top_p"] == 0.9


@pytest.mark.parametrize("text,stop,expected", [
    ("Paris\nQ: next", ("\n",), ("Paris", True)),
    ("Paris. Q: next\n", ("\n", "Q:"), ("Paris. ", True)),  # earliest stop wins, not first listed
    ("Paris", ("\n",), ("Paris", False)),
    ("Paris", (), ("Paris", False)),
    ("Paris", ("",), ("Paris", False)),  # empty stop string is ignored, not a cut at 0
])
def test_truncate_at_stop(text, stop, expected):
    assert truncate_at_stop(text, stop) == expected


class FakeIds(list):
    @property
    def shape(self):
        return (1, len(self))


class FakeBatch(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    chat_template = "yes"
    pad_token_id = 0

    def __init__(self):
        self.formatted = []

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        assert not tokenize and add_generation_prompt
        text = f"<user>{messages[0]['content']}</user><assistant>"
        self.formatted.append(text)
        return text

    def __call__(self, text, return_tensors):
        return FakeBatch(input_ids=FakeIds(range(len(text.split()))))

    def decode(self, ids, skip_special_tokens):
        return " ".join(f"t{i}" for i in ids)


class FakeModel:
    device = "cpu"

    def __init__(self, new_tokens):
        self.new_tokens = new_tokens
        self.kwargs = None

    def generate(self, input_ids, **kwargs):
        self.kwargs = kwargs
        return [list(input_ids) + self.new_tokens]


def test_hf_client_with_fake_model_uses_chat_template_and_counts_tokens():
    tok, model = FakeTokenizer(), FakeModel([7, 8])
    client = HuggingFaceClient("tiny/test", tokenizer=tok, model=model)
    out = client.complete("Capital of France?", GenerationParams(max_tokens=4))
    assert tok.formatted == ["<user>Capital of France?</user><assistant>"]
    assert out.text == "t7 t8"
    assert (out.input_tokens, out.output_tokens, out.finish_reason) == (3, 2, "stop")
    assert model.kwargs["do_sample"] is False
    assert client.name == "hf:tiny/test"


def test_hf_client_reports_length_finish_and_seeds():
    seeds = []
    client = HuggingFaceClient("tiny/test", tokenizer=FakeTokenizer(), model=FakeModel([1, 2, 3]), seed_fn=seeds.append)
    out = client.complete("q", GenerationParams(max_tokens=3, temperature=0.5, seed=11))
    assert out.finish_reason == "length"
    assert seeds == [11]


def test_hf_seed_without_seed_fn_is_an_error():
    client = HuggingFaceClient("tiny/test", tokenizer=FakeTokenizer(), model=FakeModel([1]))
    with pytest.raises(ConfigError):
        client.complete("q", GenerationParams(seed=1))


def test_hf_missing_dependency_gives_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "transformers", None)  # makes the import fail
    with pytest.raises(ConfigError, match=r"pip install"):
        HuggingFaceClient("tiny/test")


# --- factory ----------------------------------------------------------------------

@pytest.mark.parametrize("spec,expected", [
    ("openai:gpt-4o-mini", ("openai", "gpt-4o-mini")),
    ("hf:Qwen/Qwen2.5-0.5B-Instruct", ("hf", "Qwen/Qwen2.5-0.5B-Instruct")),
    ("openai-compat:qwen2.5:0.5b", ("openai-compat", "qwen2.5:0.5b")),
    (" Anthropic : claude-x ", ("anthropic", "claude-x")),
    ("echo", ("echo", "")),
])
def test_parse_spec(spec, expected):
    assert parse_spec(spec) == expected


@pytest.mark.parametrize("spec", ["gemini:pro", "openai", "openai:", ""])
def test_parse_spec_rejects_bad_specs(spec):
    with pytest.raises(ConfigError):
        parse_spec(spec)


def test_make_client_wraps_cache_outside_retry(tmp_path):
    client = make_client("openai:gpt-test", api_key="sk", cache_path=tmp_path / "c.sqlite")
    assert isinstance(client, CachedClient)
    assert isinstance(client.inner, RetryingClient)
    assert client.name == "openai:gpt-test"
    client.close()


def test_make_client_without_wrappers():
    assert isinstance(make_client("echo"), EchoClient)
    client = make_client("anthropic:claude-test", api_key="ak", retry=None)
    assert type(client).__name__ == "AnthropicClient"
    client.close()


def test_openai_compat_requires_base_url():
    with pytest.raises(ConfigError, match="base_url"):
        make_client("openai-compat:llama")


def test_mock_provider_is_built_from_kwargs_and_never_retried(tmp_path):
    client = make_client("mock:demo", answers={"q": "a"}, default="?")
    assert isinstance(client, MockClient) and client.name == "mock:demo"
    assert client.complete("q").text == "a" and client.complete("other").text == "?"
    assert isinstance(make_client("mock"), MockClient)
    cached = make_client("mock:demo", cache_path=tmp_path / "c.sqlite")
    assert isinstance(cached, CachedClient) and isinstance(cached.inner, MockClient)
