import math

import pytest
from pydantic import BaseModel

from llmeval.judges import (
    CORRECTNESS,
    FAITHFULNESS,
    HELPFULNESS,
    JudgeParseError,
    Rubric,
    cohen_kappa,
    extract_json,
    get_rubric,
    pairwise_prompt,
    parse_reply,
    percent_agreement,
    pointwise_prompt,
    repair_prompt,
)

# --- extract_json -------------------------------------------------------------


@pytest.mark.parametrize("text", [
    '{"score": 4, "reasoning": "ok"}',
    '  \n{"score": 4, "reasoning": "ok"}\n',
    '```json\n{"score": 4, "reasoning": "ok"}\n```',
    '```\n{"score": 4, "reasoning": "ok"}\n```',
    'Here is my verdict:\n{"score": 4, "reasoning": "ok"}\nHope that helps.',
    '{"score": 4, "reasoning": "ok",}',                       # trailing comma
    '{\u201cscore\u201d: 4, \u201creasoning\u201d: \u201cok\u201d}',  # curly quotes from a chat UI
])
def test_extract_json_handles_common_wrappers(text):
    assert extract_json(text) == {"score": 4, "reasoning": "ok"}


def test_braces_inside_strings_do_not_confuse_the_scanner():
    text = 'Verdict: {"reasoning": "the set {a, b} is wrong }", "score": 2} done'
    assert extract_json(text) == {"reasoning": "the set {a, b} is wrong }", "score": 2}


def test_escaped_quotes_inside_strings():
    text = 'x {"reasoning": "he said \\"5\\" but meant 3", "score": 3}'
    assert extract_json(text)["score"] == 3


def test_nested_objects_are_returned_whole():
    assert extract_json('pre {"a": {"b": 1}, "c": 2} post') == {"a": {"b": 1}, "c": 2}


def test_first_valid_object_wins():
    assert extract_json('{"score": 1} and later {"score": 5}') == {"score": 1}


def test_skips_invalid_object_and_finds_the_valid_one():
    assert extract_json('{not json} then {"score": 2}') == {"score": 2}


def test_quotes_in_prose_before_the_object_are_ignored():
    assert extract_json('The answer "Paris" is right. {"score": 5}') == {"score": 5}


@pytest.mark.parametrize("text, msg", [
    ("", "empty"),
    ("   ", "empty"),
    ("The answer is good, 5/5.", "no JSON object"),
    ("[1, 2, 3]", "no JSON object"),
    ('{"score": 4, "reasoning": }', "not valid JSON"),
])
def test_extract_json_failures_have_useful_messages(text, msg):
    with pytest.raises(JudgeParseError, match=msg):
        extract_json(text)


def test_lenient_fixes_do_not_touch_commas_inside_strings():
    assert extract_json('{"r": "a, }", "s": 1,}') == {"r": "a, }", "s": 1}


class Reply(BaseModel):
    reasoning: str
    score: int


def test_parse_reply_reports_schema_problems_by_field():
    with pytest.raises(JudgeParseError, match=r"score: .*valid integer"):
        parse_reply('{"reasoning": "x", "score": "high"}', Reply)
    with pytest.raises(JudgeParseError, match="reasoning: Field required"):
        parse_reply('{"score": 3}', Reply)


def test_parse_reply_ok():
    assert parse_reply('```json\n{"reasoning": "x", "score": "3"}\n```', Reply) == Reply(reasoning="x", score=3)


# --- rubrics ----------------------------------------------------------------


def test_builtin_rubrics_declare_their_inputs():
    assert CORRECTNESS.uses_reference and not CORRECTNESS.uses_context
    assert FAITHFULNESS.uses_context and not FAITHFULNESS.uses_reference
    assert not HELPFULNESS.uses_reference and not HELPFULNESS.uses_context


def test_normalize_maps_scale_to_unit_interval():
    assert CORRECTNESS.normalize(1) == 0.0
    assert CORRECTNESS.normalize(3) == 0.5
    assert CORRECTNESS.normalize(5) == 1.0
    with pytest.raises(ValueError, match="outside"):
        CORRECTNESS.normalize(6)


def test_rubric_needs_an_anchor_for_every_level():
    with pytest.raises(ValueError, match=r"missing \[2\]"):
        Rubric(name="x", criterion="c", scale_min=1, scale_max=3, levels={1: "bad", 3: "good"})
    with pytest.raises(ValueError, match="greater than"):
        Rubric(name="x", criterion="c", scale_min=3, scale_max=3, levels={3: "only"})
    with pytest.raises(ValueError, match="must not be empty"):
        Rubric(name="x", criterion="c", scale_min=0, scale_max=1, levels={0: "no", 1: "  "})


def test_get_rubric_from_name_dict_and_instance():
    assert get_rubric("correctness") is CORRECTNESS
    assert get_rubric(HELPFULNESS) is HELPFULNESS
    # YAML gives string keys; they are coerced to ints
    r = get_rubric({"name": "binary", "criterion": "Is it right?", "scale_min": 0, "scale_max": 1,
                    "levels": {"0": "no", "1": "yes"}})
    assert r.levels == {0: "no", 1: "yes"} and r.normalize(1) == 1.0
    with pytest.raises(ValueError, match="unknown rubric 'tone'"):
        get_rubric("tone")
    with pytest.raises(TypeError):
        get_rubric(5)  # type: ignore[arg-type]


# --- prompts ----------------------------------------------------------------


def test_pointwise_prompt_includes_reference_only_when_rubric_uses_it():
    with_ref = pointwise_prompt(CORRECTNESS, "Capital of France?", "Paris", references=("Paris",))
    assert "<reference_answer>\nParis\n</reference_answer>" in with_ref
    no_ref = pointwise_prompt(HELPFULNESS, "Capital of France?", "Paris", references=("Paris",))
    assert "reference_answer" not in no_ref
    assert "1: Does not address" in no_ref and '"score": <integer from 1 to 5>' in no_ref


def test_multiple_references_are_listed():
    p = pointwise_prompt(CORRECTNESS, "q", "a", references=("NYC", "New York City"))
    assert "- NYC\n- New York City" in p


def test_context_block_for_faithfulness():
    p = pointwise_prompt(FAITHFULNESS, "q", "a", context=("doc one", "doc two"))
    assert "<context>\ndoc one\n\ndoc two\n</context>" in p


def test_braces_in_sample_text_are_kept_verbatim():
    p = pointwise_prompt(HELPFULNESS, "format {input} please", "use {} and {0}")
    assert "format {input} please" in p and "use {} and {0}" in p


def test_pairwise_prompt_has_both_responses_in_order():
    p = pairwise_prompt(HELPFULNESS, "q", "first answer", "second answer")
    assert p.index("first answer") < p.index("second answer")
    assert '"winner": "A" | "B" | "tie"' in p


def test_repair_prompt_quotes_bad_reply_and_error_and_truncates():
    p = repair_prompt("ORIGINAL", "x" * 5000, "the reply was empty", max_reply_chars=100)
    assert p.startswith("ORIGINAL") and "because the reply was empty" in p
    assert "x" * 100 + " [truncated]" in p and "x" * 101 not in p


# --- agreement ----------------------------------------------------------------


def test_kappa_textbook_example():
    # 50 items: both yes 20, A yes/B no 5, A no/B yes 10, both no 15 -> p_o = 0.7, p_e = 0.5, kappa = 0.4
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert percent_agreement(a, b) == pytest.approx(0.7)
    assert cohen_kappa(a, b) == pytest.approx(0.4)


def test_weighted_kappa_values():
    # cross-checked once against sklearn.metrics.cohen_kappa_score (not a dependency)
    a = [1, 2, 3, 4, 5, 3, 2, 4]
    b = [1, 3, 3, 5, 4, 3, 1, 4]
    assert cohen_kappa(a, b) == pytest.approx(0.37254901960784315)
    assert cohen_kappa(a, b, weights="linear") == pytest.approx(0.6521739130434783)
    assert cohen_kappa(a, b, weights="quadratic") == pytest.approx(0.8461538461538461)


def test_weighted_kappa_rewards_near_misses():
    truth = [1, 2, 3, 4, 5] * 4
    near = [min(x + 1, 5) for x in truth]
    far = [6 - x for x in truth]
    assert cohen_kappa(truth, near, weights="quadratic") > cohen_kappa(truth, far, weights="quadratic")
    assert cohen_kappa(truth, far, weights="quadratic") < 0


def test_kappa_edge_cases():
    assert cohen_kappa([1, 2, 1], [1, 2, 1]) == 1.0
    assert math.isnan(cohen_kappa(["x"] * 4, ["x"] * 4))  # undefined, not 1.0
    assert cohen_kappa(["a", "b"], ["b", "a"]) == pytest.approx(-1.0)
    # an unused label in `labels` changes nothing for unweighted kappa
    assert cohen_kappa([1, 2, 1, 2], [1, 2, 2, 2], labels=[1, 2, 3]) == pytest.approx(cohen_kappa([1, 2, 1, 2],
                                                                                                   [1, 2, 2, 2]))


def test_kappa_input_validation():
    with pytest.raises(ValueError, match="different numbers"):
        cohen_kappa([1, 2], [1])
    with pytest.raises(ValueError, match="no items"):
        cohen_kappa([], [])
    with pytest.raises(ValueError, match="not in the label set"):
        cohen_kappa([1, 2], [1, 3], labels=[1, 2])
    with pytest.raises(ValueError, match="weights must be"):
        cohen_kappa([1, 2], [1, 2], weights="cubic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicates"):
        cohen_kappa([1, 2], [1, 2], labels=[1, 1, 2])


def test_unsortable_labels_work_unweighted_but_not_weighted():
    a = ["A", 1, "A", 1]
    b = ["A", 1, 1, 1]
    assert cohen_kappa(a, b) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="ordered labels"):
        cohen_kappa(a, b, weights="linear")
