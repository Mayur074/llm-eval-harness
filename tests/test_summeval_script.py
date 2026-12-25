"""Tests for the data handling in scripts/summeval_correlation.py, on small synthetic rows."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "summeval_correlation.py"


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("summeval_correlation", _PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def _rows(systems=("A", "B", "C"), docs=("d1", "d2")) -> list[dict]:
    """Synthetic SummEval-shaped rows (not real data)."""
    rows = []
    for k, (s, d) in enumerate((s, d) for s in systems for d in docs):
        rows.append({
            "system_id": s, "doc_id": d, "source": f"The cat sat on the mat in {d}. It was warm.",
            "reference": "The cat sat on the mat.", "system_output": f"The cat sat on the mat {s}.",
            "scores": {"coherence": 1 + k % 5, "consistency": 2.0, "fluency": 3.0, "relevance": 1 + (k * 2) % 5},
        })
    return rows


def test_parse_judge_score_follows_geval_rule(mod):
    assert mod.parse_judge_score(" 4") == 4.0
    assert mod.parse_judge_score("3.5 because ...") == 3.5
    assert mod.parse_judge_score("Score: 4") is None  # G-Eval's regex only reads a leading number
    assert mod.parse_judge_score("") is None
    assert mod.parse_judge_score("1.2.3") is None  # matched but not a float


def test_build_grid_lays_out_scores(mod):
    grid = mod.build_grid(_rows())
    assert grid.systems == ["A", "B", "C"] and grid.docs == ["d1", "d2"]
    assert grid.human["coherence"].shape == (3, 2)
    assert grid.human["coherence"][0, 0] == 1 and grid.human["coherence"][0, 1] == 2
    assert grid.outputs[("B", "d2")] == "The cat sat on the mat B."


def test_build_grid_accepts_scores_as_a_python_repr_string(mod):
    rows = _rows()
    for r in rows:
        r["scores"] = repr(r["scores"])  # how G-Eval's results files store them
    assert mod.build_grid(rows).human["fluency"].sum() == 3.0 * 6


def test_build_grid_rejects_duplicates_and_holes(mod):
    rows = _rows()
    with pytest.raises(ValueError, match="duplicate"):
        mod.build_grid([*rows, rows[0]])
    with pytest.raises(ValueError, match="incomplete grid"):
        mod.build_grid(rows[:-1])


def test_judge_scores_mean_single_and_unparseable(mod):
    rows = _rows()
    grid = mod.build_grid(rows)
    judge_rows = [{**r, "all_responses": ["oops", " 2", " 4"]} for r in rows]
    judge_rows[0]["all_responses"] = repr([" 5", " 1"])  # string form, as in the published files
    scores, info = mod.judge_scores(grid, judge_rows, "coherence")
    assert scores["judge_mean20"][0, 0] == 3.0 and scores["judge_single"][0, 0] == 5.0
    assert scores["judge_mean20"][1, 1] == 3.0 and scores["judge_single"][1, 1] == 2.0  # first parseable
    assert info == {"samples": 17, "unparseable": 5, "human_score_mismatches": 0}


def test_judge_scores_rejects_a_summary_with_no_score(mod):
    rows = _rows()
    grid = mod.build_grid(rows)
    judge_rows = [{**r, "all_responses": [" 3"]} for r in rows]
    judge_rows[2]["all_responses"] = ["n/a"]
    with pytest.raises(ValueError, match="no parseable"):
        mod.judge_scores(grid, judge_rows, "relevance")


def test_judge_scores_counts_human_score_mismatches(mod):
    rows = _rows()
    grid = mod.build_grid(rows)
    judge_rows = [{**r, "all_responses": [" 3"], "scores": {**r["scores"], "fluency": 1.0}} for r in rows]
    _, info = mod.judge_scores(grid, judge_rows, "fluency")
    assert info["human_score_mismatches"] == 6


def test_source_bigram_overlap(mod):
    src = "The cat sat on the mat."
    assert mod.source_bigram_overlap("the cat sat", src) == 1.0
    assert mod.source_bigram_overlap("a dog ran", src) == 0.0
    assert mod.source_bigram_overlap("the cat ran", src) == 0.5
    assert mod.source_bigram_overlap("cat", src) == 1.0  # no bigrams: nothing new was written


def test_score_with_harness_shapes_and_controls(mod):
    grid = mod.build_grid(_rows())
    scores = mod.score_with_harness(grid)
    assert set(scores) == set(mod.CHEAP_METRICS) | {mod.CONTROL, mod.EXTRACTIVE}
    for values in scores.values():
        assert values.shape == (3, 2) and np.all(np.isfinite(values))
    assert scores[mod.CONTROL][0, 0] == 7  # "The cat sat on the mat A." has 7 words
