import pytest

from llmeval.metrics import em, f1, normalize, token_f1


def test_normalize_strips_case_punctuation_and_articles():
    assert normalize("The  Eiffel Tower!") == "eiffel tower"
    assert normalize("An apple, a day.") == "apple day"


def test_exact_match_ignores_formatting():
    assert em("Paris.", ["paris"]) == 1.0
    assert em("Paris, France", ["Paris"]) == 0.0


def test_exact_match_takes_best_reference():
    assert em("NYC", ["New York City", "NYC"]) == 1.0


def test_token_f1_partial_credit():
    # pred tokens: paris france, ref tokens: paris -> P=0.5, R=1.0, F1=2/3
    assert token_f1("Paris, France", "Paris") == pytest.approx(2 / 3)


def test_token_f1_counts_repeated_tokens_once_per_match():
    # "paris paris" vs "paris": overlap is 1, not 2
    assert token_f1("paris paris", "paris") == pytest.approx(2 / 3)


def test_token_f1_empty_cases():
    assert token_f1("", "") == 1.0
    assert token_f1("", "paris") == 0.0
    assert token_f1("the", "paris") == 0.0  # "the" normalizes to empty


def test_f1_needs_references():
    with pytest.raises(ValueError):
        f1("paris", [])
