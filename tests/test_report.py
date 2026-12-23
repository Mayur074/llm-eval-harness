import json
import re
from pathlib import Path

import numpy as np
import pytest

from llmeval.cli import EXIT_OK, EXIT_USAGE, main
from llmeval.config import parse_config
from llmeval.experiment import RunRecord, run_from_config
from llmeval.models import MockClient
from llmeval.report import ReportError, auto_slice_keys, build_report, render_html
from llmeval.store import load_run, save_run
from llmeval.types import RunResult, SampleResult

ROOT = Path(__file__).parent.parent
CAPITALS = ROOT / "data" / "samples" / "capitals.jsonl"
FR, JP = "What is the capital of France?", "What is the capital of Japan?"


def capitals_record(answers=None) -> RunRecord:
    raw = {"name": "rep", "model": {"spec": "echo"}, "dataset": {"path": str(CAPITALS)},
           "metrics": ["exact_match", "f1"]}
    rec = run_from_config(parse_config(raw, Path(".")), client=MockClient(answers or {FR: "Paris"}, name="mock"))
    rec.manifest.git.commit, rec.manifest.git.dirty = "a" * 40, False
    return rec


def synthetic_record(scores: list[float], metadata: list[dict], *, metric: str = "acc",
                     outputs: list[str] | None = None) -> RunRecord:
    """A record with chosen per-sample scores; manifest and config borrowed from a real run."""
    base = capitals_record()
    samples = [
        SampleResult(sample_id=f"s{i:03d}", input=f"q{i}", output=(outputs[i] if outputs else f"a{i}"),
                     references=[f"r{i}"], scores={metric: v}, metadata=md)
        for i, (v, md) in enumerate(zip(scores, metadata, strict=True))
    ]
    result = RunResult(model_name="mock", dataset_name="synthetic", samples=samples,
                       aggregates={metric: float(np.mean(scores))})
    return RunRecord(config=base.config, manifest=base.manifest, result=result)


# ------------------------------------------------------------------ metadata reaches the results


def test_sample_metadata_is_saved_with_results(tmp_path):
    data = tmp_path / "d.jsonl"
    data.write_text('{"id": "a", "question": "q", "answer": "x", "metadata": {"topic": "t1"}, "level": 2}\n'
                    '{"id": "b", "question": "q2", "answer": "y"}\n', encoding="utf-8")
    raw = {"name": "m", "model": {"spec": "echo"}, "dataset": {"path": str(data)}, "metrics": ["exact_match"]}
    rec = run_from_config(parse_config(raw, Path(".")), client=MockClient({}, name="mock"))
    loaded = load_run(save_run(rec, tmp_path / "runs"))
    assert loaded.result.samples[0].metadata == {"topic": "t1", "level": 2}
    assert loaded.result.samples[1].metadata == {}


def test_runs_saved_before_metadata_existed_still_load():
    old = json.loads((ROOT / "baselines" / "arithmetic_sim" / "samples.jsonl").read_text().splitlines()[0])
    old.pop("metadata", None)
    assert SampleResult.model_validate(old).metadata == {}


# ------------------------------------------------------------------ slices


def test_auto_slice_keys_skip_ids_lists_and_single_levels():
    md = [{"topic": "a" if i < 5 else "b", "uid": str(i), "tags": ["x"], "const": 1} for i in range(10)]
    assert auto_slice_keys(synthetic_record([1.0] * 10, md)) == ["topic"]


def test_auto_slice_keys_respect_max_levels():
    md = [{"k": str(i % 4)} for i in range(12)]
    rec = synthetic_record([1.0] * 12, md)
    assert auto_slice_keys(rec, max_levels=4) == ["k"]
    assert auto_slice_keys(rec, max_levels=3) == []


def test_missing_values_get_their_own_level_and_bools_print_lowercase():
    md = [{"flag": True}, {"flag": False}, {}, {"flag": True}]
    report = build_report(synthetic_record([1, 0, 1, 1], md), slice_by=["flag"])
    levels = {lv.level: lv.n for lv in report.slices[0].levels}
    assert levels == {"true": 2, "false": 1, "(missing)": 1}


def test_slice_means_and_differences_are_exact():
    scores = [1, 1, 1, 0, 0, 0, 1, 0]  # group a, then group b
    md = [{"g": "a"}] * 4 + [{"g": "b"}] * 4
    report = build_report(synthetic_record(scores, md), slice_by=["g"])
    a, b = report.slices[0].levels
    assert (a.level, a.metrics[0].mean, a.metrics[0].diff_vs_rest) == ("a", 0.75, 0.5)
    assert (b.level, b.metrics[0].mean, b.metrics[0].diff_vs_rest) == ("b", 0.25, -0.5)
    assert a.metrics[0].ci.method == "wilson"


def test_two_level_key_is_tested_once():
    md = [{"g": "a"}] * 30 + [{"g": "b"}] * 30
    report = build_report(synthetic_record([1.0] * 25 + [0.0] * 35, md), slice_by=["g"])
    a, b = report.slices[0].levels
    assert a.metrics[0].p_value == b.metrics[0].p_value
    assert a.metrics[0].p_value_holm == b.metrics[0].p_value_holm
    assert any("1 slice-vs-rest tests" in n for n in report.notes)


def test_a_real_slice_difference_is_flagged_and_noise_is_not():
    rng = np.random.default_rng(0)
    n = 300
    md = [{"kind": ["easy", "hard", "mid"][i % 3], "noise": ["x", "y", "z"][int(rng.integers(3))]}
          for i in range(n)]
    p_correct = {"easy": 0.9, "mid": 0.75, "hard": 0.4}
    scores = [float(rng.random() < p_correct[m["kind"]]) for m in md]
    report = build_report(synthetic_record(scores, md), slice_by=["kind", "noise"], n_permutations=4000)
    by_key = {g.key: {lv.level: lv.metrics[0] for lv in g.levels} for g in report.slices}
    assert by_key["kind"]["hard"].p_value_holm < 0.01 and by_key["kind"]["hard"].diff_vs_rest < 0
    assert by_key["kind"]["easy"].p_value_holm < 0.05
    assert all(sm.p_value_holm > 0.05 for sm in by_key["noise"].values())
    # Holm never lowers a p-value
    assert all(sm.p_value_holm >= sm.p_value for g in by_key.values() for sm in g.values())


def test_single_sample_slice_has_no_test_or_interval():
    md = [{"g": "a"}] * 5 + [{"g": "b"}]
    report = build_report(synthetic_record([1, 0, 1, 0, 1, 0], md), slice_by=["g"])
    b = next(lv for lv in report.slices[0].levels if lv.level == "b")
    assert b.metrics[0].ci is None and b.metrics[0].p_value is None
    assert b.metrics[0].diff_vs_rest == pytest.approx(0 - 0.6)
    assert any("fewer than 30" in n for n in report.notes)


def test_unknown_slice_key_is_an_error():
    with pytest.raises(ReportError, match="no sample has metadata key"):
        build_report(synthetic_record([1, 0], [{"g": "a"}, {"g": "b"}]), slice_by=["topic"])


def test_bad_options_are_errors():
    rec = synthetic_record([1, 0], [{}, {}])
    with pytest.raises(ReportError):
        build_report(rec, worst_k=-1)
    with pytest.raises(ReportError):
        build_report(rec, max_levels=1)


# ------------------------------------------------------------------ worst samples and regressions


def test_worst_samples_are_lowest_first_with_ties_in_run_order():
    report = build_report(synthetic_record([0.5, 0.0, 0.9, 0.0, 0.0, 0.2], [{}] * 6), worst_k=2)
    w = report.worst[0]
    assert w.sample_ids == ["s001", "s003"] and w.values == [0.0, 0.0]
    assert w.n_tied == 3


def test_worst_k_zero_lists_nothing():
    report = build_report(synthetic_record([0.5, 0.0], [{}] * 2), worst_k=0)
    assert report.worst[0].sample_ids == [] and report.worst[0].n_tied == 0


def test_baseline_gives_comparison_and_biggest_drops():
    base = capitals_record({FR: "Paris", JP: "Tokyo"})
    cand = capitals_record({FR: "Paris"})
    report = build_report(cand, baseline=base)
    assert report.comparison is not None and report.comparison.n_paired == 8
    em = next(r for r in report.regressions if r.metric == "exact_match")
    assert em.values == [-1.0] and len(em.sample_ids) == 1
    jp = next(s for s in report.samples if s.sample_id == em.sample_ids[0])
    assert jp.baseline_output == "Tokyo" and jp.baseline_scores["exact_match"] == 1.0


def test_no_drops_means_no_regression_entries():
    base = capitals_record({FR: "Paris"})
    report = build_report(base, baseline=base)
    assert all(r.sample_ids == [] for r in report.regressions)


# ------------------------------------------------------------------ HTML


def test_html_escapes_untrusted_text_and_pins_the_script():
    evil = '<script>alert(1)</script><img src=x onerror=alert(2)>'
    rec = synthetic_record([0.0, 1.0], [{"tag": evil}, {"tag": "ok"}], outputs=[evil, "fine"])
    rec.result.samples[0].details = {"acc": {"reasoning": evil, "claims": [{"claim": evil, "label": "not_found"}]}}
    html = render_html(build_report(rec, slice_by=["tag"]))
    assert "<script>alert" not in html and "<img src=x" not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert html.count("<script>") == 1
    csp = re.search(r'Content-Security-Policy" content="([^"]+)"', html).group(1)
    assert "default-src 'none'" in csp and "script-src 'sha256-" in csp and "unsafe-inline" not in csp.split(
        "script-src")[1]


def test_inline_script_matches_its_csp_hash():
    import base64
    import hashlib

    html = render_html(build_report(synthetic_record([1, 0], [{}, {}])))
    script = re.search(r"<script>(.*?)</script>", html, re.S).group(1)
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert f"'sha256-{digest}'" in html


def test_html_is_deterministic():
    rec = capitals_record()
    assert render_html(build_report(rec)) == render_html(build_report(rec))


def test_html_shows_judge_reasoning_and_claims():
    rec = synthetic_record([0.0, 1.0], [{}, {}])
    rec.result.samples[0].details = {"acc": {"reasoning": "the answer names the wrong city", "score": 1,
                                             "claims": [{"claim": "Sydney is the capital", "label": "contradicted",
                                                         "evidence": "Canberra is the capital",
                                                         "evidence_found": True}]}}
    html = render_html(build_report(rec))
    assert "the answer names the wrong city" in html
    assert "Sydney is the capital" in html and "contradicted" in html
    assert "&quot;score&quot;: 1" in html  # leftover details as JSON


def test_sample_ids_are_safe_anchors():
    rec = synthetic_record([0.0, 1.0], [{}, {}])
    rec.result.samples[0].sample_id = "a b'\"<>"
    html = render_html(build_report(rec))
    assert re.search(r"id='s-[0-9a-f]{12}'", html)


# ------------------------------------------------------------------ CLI


def test_report_command_writes_html_into_the_run(tmp_path, capsys):
    run_dir = save_run(capitals_record(), tmp_path / "runs")
    assert main(["report", str(run_dir)]) == EXIT_OK
    html = (run_dir / "report.html").read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>") and "exact_match" in html
    assert load_run(run_dir).manifest.run_id == run_dir.name  # an extra file doesn't break the run


def test_report_command_json_with_baseline_and_slices(tmp_path):
    root = ROOT / "baselines" / "arithmetic_sim"
    out = tmp_path / "r.json"
    assert main(["report", str(root), "--baseline", str(root), "--slice-by", "op", "--json", "-o", str(out)]) == 0
    data = json.loads(out.read_text())
    assert [g["key"] for g in data["slices"]] == ["op"]
    assert all(m["delta"] == 0 for m in data["comparison"]["metrics"])


def test_report_command_rejects_conflicting_and_unknown_slices(tmp_path, capsys):
    root = str(ROOT / "baselines" / "arithmetic_sim")
    assert main(["report", root, "--slice-by", "op", "--no-slices", "-o", str(tmp_path / "x.html")]) == EXIT_USAGE
    assert main(["report", root, "--slice-by", "nope", "-o", str(tmp_path / "x.html")]) == EXIT_USAGE
    assert "no sample has metadata key" in capsys.readouterr().err
