from pathlib import Path

import pytest

from llmeval.compare import compare_runs, format_comparison
from llmeval.config import parse_config
from llmeval.experiment import run_from_config
from llmeval.models import MockClient

DATA = Path(__file__).parent.parent / "data" / "samples" / "capitals.jsonl"
FR, JP, AU = ("What is the capital of France?", "What is the capital of Japan?", "What is the capital of Australia?")


def record(answers, **changes):
    raw = {"name": "t", "model": {"spec": "echo"}, "dataset": {"path": str(DATA)},
           "metrics": ["exact_match", "f1"], **changes}
    rec = run_from_config(parse_config(raw, Path(".")), client=MockClient(answers, name=f"mock:{len(answers)}"))
    # Pretend both runs come from the same clean commit, so only the differences under test show up.
    rec.manifest.git.commit, rec.manifest.git.dirty = "a" * 40, False
    return rec


def test_paired_deltas_wins_losses_ties():
    a = record({FR: "Paris", JP: "Kyoto"})
    b = record({FR: "Paris", JP: "Tokyo", AU: "Canberra"})
    c = compare_runs(a, b)
    em = next(m for m in c.metrics if m.metric == "exact_match")
    assert c.n_paired == 8
    assert em.mean_a == pytest.approx(1 / 8) and em.mean_b == pytest.approx(3 / 8)
    assert em.delta == pytest.approx(2 / 8)
    assert (em.wins, em.losses, em.ties) == (2, 0, 6)
    assert c.warnings == []


def test_direction_is_b_minus_a():
    a, b = record({FR: "Paris"}), record({})
    em = next(m for m in compare_runs(a, b).metrics if m.metric == "exact_match")
    assert em.delta < 0 and (em.wins, em.losses) == (0, 1)


def test_identical_runs_are_all_ties():
    a = record({FR: "Paris"})
    c = compare_runs(a, a)
    assert all(m.delta == 0 and m.ties == 8 for m in c.metrics)


def test_compares_only_shared_samples_and_warns():
    a = record({FR: "Paris"})
    b = record({FR: "Paris"}, dataset={"path": str(DATA), "limit": 3})
    c = compare_runs(a, b)
    assert c.n_paired == 3 and len(c.only_in_a) == 5 and c.only_in_b == []
    assert any("sample sets differ" in w for w in c.warnings)
    # the full-run mean for A was 1/8; on the 3 shared samples it is 1/3
    em = next(m for m in c.metrics if m.metric == "exact_match")
    assert em.mean_a == pytest.approx(1 / 3)


def test_no_shared_samples():
    a = record({})
    b = record({})
    for s in b.result.samples:
        s.sample_id = "other-" + s.sample_id
    c = compare_runs(a, b)
    assert c.n_paired == 0 and c.metrics == []
    assert any("nothing to compare" in w for w in c.warnings)
    format_comparison(c)  # must not crash on an empty table


def test_metrics_in_only_one_run_are_skipped_with_warning():
    a = record({FR: "Paris"})
    b = record({FR: "Paris"}, metrics=["exact_match", "rouge_l"])
    c = compare_runs(a, b)
    assert [m.metric for m in c.metrics] == ["exact_match"]
    assert any("f1" in w and "rouge_l" in w for w in c.warnings)


def test_warns_on_config_dataset_and_commit_differences():
    a = record({})
    b = record({}, params={"temperature": 0.5})
    b.manifest.dataset.sha256 = "0" * 64
    b.manifest.git.commit = "b" * 40
    b.manifest.git.dirty = True
    w = " | ".join(compare_runs(a, b).warnings)
    assert "configs differ in more than the model: params" in w
    assert "dataset files differ" in w
    assert "different commits" in w and "uncommitted changes" in w


def test_model_and_dataset_path_differences_alone_do_not_warn(tmp_path):
    copy = tmp_path / "capitals.jsonl"
    copy.write_bytes(DATA.read_bytes())
    a = record({}, name="a", model={"spec": "openai:gpt-4o-mini"})
    b = record({}, name="b", dataset={"path": str(copy)})
    assert compare_runs(a, b).warnings == []


def test_format_comparison_table():
    text = format_comparison(compare_runs(record({}), record({FR: "Paris"})))
    assert "exact_match" in text and "+0.1250" in text and "paired samples: 8" in text
