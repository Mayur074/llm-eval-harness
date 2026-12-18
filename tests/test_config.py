from pathlib import Path

import pytest
import yaml

from llmeval.config import RunConfig, RunConfigError, apply_overrides, check_template, load_config, parse_config
from llmeval.models import GenerationParams, RetryPolicy

DATA = Path(__file__).parent.parent / "data" / "samples" / "capitals.jsonl"


def write_config(tmp_path: Path, body: dict, name: str = "run.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    return path


def minimal(**extra) -> dict:
    return {"name": "t", "model": {"spec": "echo"}, "dataset": {"path": str(DATA)}, "metrics": ["f1"], **extra}


def test_minimal_config_gets_defaults(tmp_path):
    cfg = load_config(write_config(tmp_path, minimal()))
    assert cfg.template == "{input}"
    assert cfg.params == GenerationParams()
    assert cfg.model.retry == RetryPolicy()
    assert cfg.seed == 0
    assert [m.result_name for m in cfg.metrics] == ["f1"]


def test_metric_shorthand_and_alias(tmp_path):
    body = minimal(metrics=["f1", {"name": "embedding_similarity", "as": "emb", "params": {"embedder": "hashing"}}])
    cfg = load_config(write_config(tmp_path, body))
    assert [m.result_name for m in cfg.metrics] == ["f1", "emb"]
    assert cfg.metrics[1].params == {"embedder": "hashing"}


def test_duplicate_result_names_rejected(tmp_path):
    with pytest.raises(RunConfigError, match="duplicate metric result names"):
        load_config(write_config(tmp_path, minimal(metrics=["f1", "f1"])))


def test_same_metric_twice_with_different_aliases_is_fine(tmp_path):
    cfg = load_config(write_config(tmp_path, minimal(metrics=["f1", {"name": "f1", "as": "f1_again"}])))
    assert len(cfg.metrics) == 2


def test_relative_paths_resolve_against_config_file_not_cwd(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "d.jsonl").write_text('{"input": "q", "answer": "a"}\n')
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    path = write_config(cfg_dir, {**minimal(), "dataset": {"path": "../data/d.jsonl"},
                                  "model": {"spec": "echo", "cache": "../.cache/c.sqlite"}})
    monkeypatch.chdir(tmp_path.parent)  # somewhere unrelated
    cfg = load_config(path)
    assert cfg.dataset.path == (data_dir / "d.jsonl").resolve()
    assert cfg.model.cache == (tmp_path / ".cache" / "c.sqlite").resolve()
    assert cfg.output_dir == Path("runs")  # stays relative to where the command runs


def test_missing_dataset_is_a_config_error(tmp_path):
    with pytest.raises(RunConfigError, match="dataset not found"):
        load_config(write_config(tmp_path, {**minimal(), "dataset": {"path": "nope.jsonl"}}))


@pytest.mark.parametrize("key", ["api_key", "API_KEY", "openai-api-key", "auth_token", "client_secret", "password"])
def test_credentials_in_model_kwargs_are_rejected(tmp_path, key):
    body = {**minimal(), "model": {"spec": "openai:gpt-4o-mini", "kwargs": {key: "sk-123"}}}
    with pytest.raises(RunConfigError, match="credentials don't belong"):
        load_config(write_config(tmp_path, body))


def test_harmless_kwargs_are_allowed(tmp_path):
    body = {**minimal(), "model": {"spec": "openai-compat:llama", "kwargs": {"base_url": "http://x/v1", "timeout": 5}}}
    assert load_config(write_config(tmp_path, body)).model.kwargs["timeout"] == 5


def test_unknown_keys_are_rejected_with_their_location(tmp_path):
    with pytest.raises(RunConfigError) as e:
        load_config(write_config(tmp_path, minimal(paramz={"temperature": 1})))
    assert "paramz" in str(e.value)
    with pytest.raises(RunConfigError, match=r"params\.temprature"):
        load_config(write_config(tmp_path, minimal(params={"temprature": 1})))


def test_bad_provider_in_spec(tmp_path):
    with pytest.raises(RunConfigError, match="unknown provider"):
        load_config(write_config(tmp_path, {**minimal(), "model": {"spec": "gemini:pro"}}))


def test_retry_null_disables_retries(tmp_path):
    cfg = load_config(write_config(tmp_path, {**minimal(), "model": {"spec": "echo", "retry": None}}))
    assert cfg.model.retry is None


@pytest.mark.parametrize("name", ["", "has space", "../escape", "-leading-dash", "x" * 81])
def test_run_name_must_be_safe_for_a_directory(tmp_path, name):
    with pytest.raises(RunConfigError, match="name"):
        load_config(write_config(tmp_path, minimal(name=name)))


@pytest.mark.parametrize("template, msg", [
    ("Q: {question}", "unknown fields"),
    ("no placeholders", "never uses {input}"),
    ("Q: {input", "bad template"),
    ("{input} {0}", "unknown fields"),
])
def test_bad_templates(template, msg):
    with pytest.raises(ValueError, match=msg):
        check_template(template)


def test_template_with_escaped_braces_and_context_is_ok():
    check_template('Context: {context}\nReturn JSON like {{"answer": ...}}\nQ: {input}')


def test_template_file_is_read_and_inlined(tmp_path):
    (tmp_path / "p.txt").write_text("Q: {input}\nA:", encoding="utf-8")
    cfg = load_config(write_config(tmp_path, minimal(template_file="p.txt")))
    assert cfg.template == "Q: {input}\nA:"
    assert cfg.template_file == (tmp_path / "p.txt").resolve()


def test_template_file_contents_are_validated(tmp_path):
    (tmp_path / "p.txt").write_text("Q: {question}", encoding="utf-8")
    with pytest.raises(RunConfigError, match="unknown fields"):
        load_config(write_config(tmp_path, minimal(template_file="p.txt")))


def test_template_and_template_file_are_exclusive(tmp_path):
    (tmp_path / "p.txt").write_text("{input}", encoding="utf-8")
    with pytest.raises(RunConfigError, match="either template or template_file"):
        load_config(write_config(tmp_path, minimal(template="Q: {input}", template_file="p.txt")))


def test_missing_template_file(tmp_path):
    with pytest.raises(RunConfigError, match="cannot read template_file"):
        load_config(write_config(tmp_path, minimal(template_file="missing.txt")))


def test_unreadable_and_non_mapping_files(tmp_path):
    with pytest.raises(RunConfigError, match="cannot read config"):
        load_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [unclosed", encoding="utf-8")
    with pytest.raises(RunConfigError, match="not valid YAML"):
        load_config(bad)
    lst = tmp_path / "list.yaml"
    lst.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(RunConfigError, match="mapping at the top level"):
        load_config(lst)


# --- overrides -------------------------------------------------------------

def test_overrides_parse_values_as_yaml(tmp_path):
    cfg = load_config(write_config(tmp_path, minimal()), [
        "params.temperature=0.7", "params.seed=3", "params.stop=[\"\\n\"]", "dataset.limit=2",
        "dataset.shuffle=true", "name=renamed",
    ])
    assert cfg.params.temperature == 0.7 and cfg.params.seed == 3 and cfg.params.stop == ("\n",)
    assert cfg.dataset.limit == 2 and cfg.dataset.shuffle is True
    assert cfg.name == "renamed"


def test_override_into_metric_shorthand_expands_it():
    raw = {"metrics": ["f1", "embedding_similarity"]}
    apply_overrides(raw, ["metrics.1.params.embedder=hashing"])
    assert raw["metrics"] == ["f1", {"name": "embedding_similarity", "params": {"embedder": "hashing"}}]


def test_override_creates_missing_sections():
    raw: dict = {}
    apply_overrides(raw, ["model.kwargs.base_url=http://localhost:8000/v1"])
    assert raw == {"model": {"kwargs": {"base_url": "http://localhost:8000/v1"}}}


def test_override_value_with_equals_sign_is_kept_whole():
    raw: dict = {}
    apply_overrides(raw, ["description=a=b"])
    assert raw["description"] == "a=b"


def test_empty_override_value_is_empty_string():
    raw: dict = {}
    apply_overrides(raw, ["description="])
    assert raw["description"] == ""


@pytest.mark.parametrize("override, msg", [
    ("no_equals_sign", "key.path=value"),
    ("=value", "key.path=value"),
    ("metrics.5=f1", "not a valid index"),
    ("metrics.x=f1", "not a valid index"),
    ("name.sub=1", "is a value, not a section"),
    ("params={unclosed", "not valid YAML"),
])
def test_bad_overrides(override, msg):
    raw = {"name": "t", "metrics": ["f1"]}
    with pytest.raises(RunConfigError, match=msg):
        apply_overrides(raw, [override])


# --- config hash ------------------------------------------------------------

def _cfg(**changes) -> RunConfig:
    return parse_config({**minimal(), **changes}, Path("."))


def test_hash_ignores_bookkeeping_fields():
    base = _cfg().config_hash()
    assert _cfg(name="other", description="notes", output_dir="elsewhere").config_hash() == base
    assert _cfg(model={"spec": "echo", "cache": "/tmp/x.sqlite"}).config_hash() == base


def test_hash_changes_with_anything_that_affects_scores():
    base = _cfg().config_hash()
    changed = [
        _cfg(params={"temperature": 0.5}),
        _cfg(template="Q: {input}"),
        _cfg(metrics=["f1", "exact_match"]),
        _cfg(seed=1),
        _cfg(model={"spec": "mock:x"}),
        _cfg(dataset={"path": str(DATA), "limit": 3}),
    ]
    hashes = {c.config_hash() for c in changed}
    assert base not in hashes and len(hashes) == len(changed)


def test_hash_is_stable_across_key_order(tmp_path):
    a = write_config(tmp_path, minimal(params={"temperature": 0.0, "max_tokens": 8}), "a.yaml")
    body = minimal(params={"max_tokens": 8, "temperature": 0.0})
    b = write_config(tmp_path, dict(reversed(list(body.items()))), "b.yaml")
    assert load_config(a).config_hash() == load_config(b).config_hash()


@pytest.mark.parametrize("text, expected", [
    ("Q: {input}\\nA:", "Q: {input}\\nA:"),  # looks like a YAML mapping, must stay text
    ("a: b", "a: b"),
    ("- item", "- item"),
    ("{a: 1}", {"a": 1}),
    ("[1, 2]", [1, 2]),
    ("null", None),
    ("012", 10),  # PyYAML is YAML 1.1: leading zero means octal, same as inside the config file
])
def test_override_values_that_look_like_yaml_structures(text, expected):
    raw: dict = {}
    apply_overrides(raw, [f"x={text}"])
    assert raw["x"] == expected


def test_unparseable_plain_text_override_stays_text():
    raw: dict = {}
    apply_overrides(raw, ["description=it's: {broken"])
    assert raw["description"] == "it's: {broken"


# --- concurrency, rate limits and pricing (day 5) ----------------------------

_DAY5_DATA = Path(__file__).parent.parent / "data" / "samples" / "capitals.jsonl"


def _speed_config(**changes):
    raw = {"name": "t", "model": {"spec": "echo"}, "dataset": {"path": str(_DAY5_DATA)},
           "metrics": ["exact_match"], **changes}
    return parse_config(raw, Path("."))


def test_speed_and_cost_settings_parse():
    cfg = _speed_config(concurrency=8, model={
        "spec": "echo",
        "rate_limit": {"requests_per_minute": 500, "tokens_per_minute": 200000},
        "pricing": {"input_per_mtok": 0.15, "output_per_mtok": 0.6},
    })
    assert cfg.concurrency == 8
    assert cfg.model.rate_limit.requests_per_minute == 500
    assert cfg.model.pricing.output_per_mtok == 0.6


@pytest.mark.parametrize("bad", [
    {"concurrency": 0},
    {"concurrency": 1000},
    {"model": {"spec": "echo", "rate_limit": {}}},
    {"model": {"spec": "echo", "rate_limit": {"requests_per_minte": 5}}},
    {"model": {"spec": "echo", "pricing": {"input_per_mtok": -1, "output_per_mtok": 0}}},
])
def test_bad_speed_and_cost_settings_are_rejected(bad):
    with pytest.raises(RunConfigError):
        _speed_config(**bad)


def test_speed_and_cost_settings_do_not_change_the_config_hash():
    base = _speed_config().config_hash()
    tuned = _speed_config(concurrency=16, model={
        "spec": "echo", "rate_limit": {"requests_per_minute": 10},
        "pricing": {"input_per_mtok": 1, "output_per_mtok": 1},
    }).config_hash()
    assert base == tuned
