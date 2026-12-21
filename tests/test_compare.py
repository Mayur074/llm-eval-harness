from pathlib import Path

import pytest

from llmeval.compare import Comparison, compare_runs, format_comparison, format_power, power_analysis
from llmeval.config import parse_config
from llmeval.experiment import run_from_config
from llmeval.models import MockClient
from llmeval.stats import minimum_detectable_effect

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


ALL_RIGHT = {FR: "Paris", JP: "Tokyo", AU: "Canberra", "What is the capital of India?": "New Delhi",
             "What is the capital of Brazil?": "Brasilia", "What is the capital of Canada?": "Ottawa",
             "What is the capital of Kenya?": "Nairobi", "What is the capital of Turkey?": "Ankara"}


def test_each_delta_gets_a_ci_and_paired_p_values():
    a, b = record({}), record(ALL_RIGHT)
    c = compare_runs(a, b)
    em = next(m for m in c.metrics if m.metric == "exact_match")
    assert em.wins == 8
    # 8 of 8 samples improve: the exact two-sided sign-flip p-value is 2 / 2**8.
    assert em.p_value == pytest.approx(2 / 256)
    assert em.ci is not None and em.ci.estimate == pytest.approx(em.delta)
    assert em.ci.low <= em.delta <= em.ci.high
    assert all(m.p_value_holm is not None and m.p_value_holm >= m.p_value for m in c.metrics)
    assert em.significant and c.confidence == 0.95


def test_stats_are_reproducible_and_seeded():
    a, b = record({FR: "Paris"}), record({FR: "Paris", JP: "Tokyo", AU: "Canberra"})
    assert compare_runs(a, b, seed=3).model_dump() == compare_runs(a, b, seed=3).model_dump()


def test_identical_runs_are_not_significant():
    a = record({FR: "Paris"})
    for m in compare_runs(a, a).metrics:
        assert m.p_value == 1.0 and m.ci is not None and m.ci.width == 0 and not m.significant


def test_single_shared_sample_has_no_stats():
    a = record({FR: "Paris"}, dataset={"path": str(DATA), "limit": 1})
    b = record({}, dataset={"path": str(DATA), "limit": 1})
    c = compare_runs(a, b)
    assert c.n_paired == 1 and all(m.ci is None and m.p_value is None and not m.significant for m in c.metrics)
    assert "n/a" in format_comparison(c)


def test_comparison_round_trips_through_json():
    c = compare_runs(record({}), record({FR: "Paris"}))
    assert Comparison.model_validate_json(c.model_dump_json()) == c


def test_format_shows_ci_p_values_and_small_sample_note():
    text = format_comparison(compare_runs(record({}), record({FR: "Paris"})))
    assert "95% CI" in text and "p (Holm)" in text and "only 8 paired samples" in text


def test_power_analysis_for_two_runs_and_one_run():
    a, b = record({FR: "Paris"}), record({FR: "Paris", JP: "Tokyo", AU: "Canberra"})
    paired = power_analysis(a, b, [50, 200])
    em = next(m for m in paired.metrics if m.metric == "exact_match")
    # differences are [0, 1, 1, 0, 0, 0, 0, 0]
    assert em.sd == pytest.approx(0.46291, rel=1e-4)
    assert em.rows[0].mde == pytest.approx(minimum_detectable_effect(em.sd, 50))
    assert paired.n_pilot == 8 and paired.run_b is not None
    single = power_analysis(a, None, [100])
    assert single.run_b is None and "CI half-width" in format_power(single)
    assert "MDE" in format_power(paired)


def test_power_analysis_validates_inputs():
    a = record({})
    with pytest.raises(ValueError):
        power_analysis(a, None, [])
    with pytest.raises(ValueError):
        power_analysis(a, None, [1])
    tiny = record({}, dataset={"path": str(DATA), "limit": 1})
    with pytest.raises(ValueError, match="at least 2"):
        power_analysis(tiny, None, [50])
