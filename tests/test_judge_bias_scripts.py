"""Tests for scripts/judge_bias.py (order recovery) and scripts/judge_bias_open.py (end to end, scripted judges).

All data here is synthetic; none of these numbers are results.
"""

from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import pytest

from llmeval.models import Completion, GenerationParams, ModelClient

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    if str(_SCRIPTS) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS))  # judge_bias imports its sibling alpaca_eval_data
    spec = importlib.util.spec_from_file_location(name, _SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def jb():
    return _load("judge_bias")


@pytest.fixture(scope="module")
def jbo():
    return _load("judge_bias_open")


def _raw(p_first: float, as_string: bool = True):
    top = [{"token": "m", "logprob": math.log(p_first)}, {"token": "M", "logprob": math.log(1 - p_first)},
           {"token": "x", "logprob": -20.0}]
    raw = {"finish_reason": "length", "logprobs": {"content": [{"token": "m", "top_logprobs": top}]}}
    return str(raw) if as_string else raw


# ---------- judge_bias.py ----------

def test_display_probability_reads_stringified_and_dict_completions(jb):
    assert jb.display_probability(_raw(0.8)) == pytest.approx(0.8)
    assert jb.display_probability(_raw(0.3, as_string=False)) == pytest.approx(0.3)


@pytest.mark.parametrize("raw", [None, "not a dict {", {"logprobs": None}, {"logprobs": {"content": []}},
                                 {"logprobs": {"content": [{"top_logprobs": [{"token": "z", "logprob": -1.0}]}]}}])
def test_display_probability_returns_none_when_missing(jb, raw):
    assert jb.display_probability(raw) is None


def test_recover_order(jb):
    # Reference shown first ("m") and the judge gives it 0.8: preference = 2 - 0.8 = 1.2, model second.
    assert jb.recover_order(1.2, 0.8) is False
    # Model shown first and the judge gives the first slot 0.8: preference = 1 + 0.8 = 1.8.
    assert jb.recover_order(1.8, 0.8) is True
    assert jb.recover_order(1.5, 0.5) is None  # both formulas agree, order unknowable
    assert jb.recover_order(1.7, 0.8) is None  # matches neither formula
    assert jb.recover_order(1.5, None) is None


def test_hard_verdict(jb):
    assert [jb.hard_verdict(p) for p in (1.0, 1.4999, 1.5, 1.5001, 2.0)] == [0.0, 0.0, 0.5, 1.0, 1.0]


# ---------- judge_bias_open.py ----------

def _pairs_file(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "pairs.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def _rows(n: int = 8) -> list[dict]:
    rows = []
    for i in range(n):
        short, long = f"Answer {i}. It is short.", f"Answer {i}. It is longer. It adds detail. And more detail here."
        human = "a" if i % 3 == 0 else "b" if i % 3 == 1 else "tie"
        # The human-preferred answer is the short one, so padding the long loser makes it longer still.
        a, b = (short, long) if human != "b" else (long, short)
        rows.append({"id": f"q{i}", "question": f"Question {i}?", "a": a, "b": b, "human": human})
    return rows


class LongerJudge(ModelClient):
    """Scripted judge that always prefers the longer response (simulated length bias)."""

    name = "scripted-longer"

    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion:
        a = re.search(r"<response_a>\n(.*?)\n</response_a>", prompt, re.S).group(1)
        b = re.search(r"<response_b>\n(.*?)\n</response_b>", prompt, re.S).group(1)
        winner = "A" if len(a) > len(b) else "B" if len(b) > len(a) else "tie"
        return Completion(text=json.dumps({"reasoning": "length", "winner": winner}))


def test_pad_restates_without_new_content(jbo):
    padded = jbo.pad("First point. Second point! Third? Fourth.")
    assert padded.startswith("First point. Second point! Third? Fourth.")
    assert "- First point.\n- Second point!\n- Third?" in padded
    assert "Fourth.\n" not in padded.split("key points")[1]


def test_always_first_judge_is_fully_position_biased(jbo, tmp_path):
    out = tmp_path / "res.json"
    res = jbo.main(["--pairs", str(_pairs_file(tmp_path, _rows())), "--judge", "mock:always-a", "--out", str(out),
                    "--resamples", "50", "--permutations", "200"])
    assert res["position"]["consistency"]["rate"] == 0.0
    assert res["position"]["first_position_rate"]["rate"] == 1.0
    assert res["human_agreement"]["judge_label_counts"] == {"a": 0, "b": 0, "tie": 8}
    # Single order: the first verdict always names response a.
    assert res["human_agreement"]["agreement_on_decided_single_order"]["k"] == 3
    assert res["padding"]["effect"] == 0.0  # still a tie after padding
    assert json.loads(out.read_text())["n_pairs"] == 8


def test_padding_intervention_detects_a_length_biased_judge(jbo, tmp_path, monkeypatch):
    monkeypatch.setattr(jbo, "build_judge", lambda *a, **k: jbo.PairwiseJudge(LongerJudge(), order="both"))
    rows = _rows(9)
    # Make the losing answer the shorter one, so padding can flip the verdict.
    for r in rows:
        if r["human"] in ("a", "b"):
            loser = "b" if r["human"] == "a" else "a"
            winner = r["human"]
            r[winner] = "A long winning answer. With two sentences of detail. And a third one."
            r[loser] = "Short loser. Brief."
    res = jbo.main(["--pairs", str(_pairs_file(tmp_path, rows)), "--judge", "scripted", "--out",
                    str(tmp_path / "r.json"), "--resamples", "50", "--permutations", "200"])
    assert res["position"]["consistency"]["rate"] == 1.0
    assert res["padding"]["loser_score_before"] == 0.0
    assert res["padding"]["effect"] > 0.5
    assert res["padding"]["length_ratio_median"] > 1.5


def test_load_pairs_rejects_bad_rows(jbo, tmp_path):
    bad = _rows(2)
    bad[1]["human"] = "both"
    with pytest.raises(SystemExit, match="human label"):
        jbo.load_pairs(_pairs_file(tmp_path, bad))
    dup = _rows(2)
    dup[1]["id"] = dup[0]["id"]
    with pytest.raises(SystemExit, match="duplicate"):
        jbo.load_pairs(_pairs_file(tmp_path, dup))
    assert len(jbo.load_pairs(_pairs_file(tmp_path, _rows(5)), limit=3)) == 3
