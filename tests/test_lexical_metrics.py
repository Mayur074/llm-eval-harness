import math
import random

import pytest

from llmeval.metrics import (
    MetricInput,
    corpus_bleu,
    get_metric,
    lcs_length,
    rouge_l,
    rouge_n,
    sentence_bleu,
    tokenize_13a,
)
from llmeval.metrics.bleu import BleuStats, bleu_from_stats, segment_stats
from llmeval.metrics.rouge import RougeNMetric, rouge_tokenize

VOCAB = ["the", "cat", "sat", "on", "a", "mat", "dog", "ran", "to", "park", "Paris", "is", "capital", "of",
         "France", ",", ".", "3.5", "km", "e-mail", "U.S.", "(", ")", "it's", "100", "-", "?"]


def random_pairs(n: int, seed: int) -> list[tuple[str, list[str]]]:
    rng = random.Random(seed)
    pairs = []
    for _ in range(n):
        hyp = " ".join(rng.choices(VOCAB, k=rng.randint(0, 14)))
        refs = [" ".join(rng.choices(VOCAB, k=rng.randint(1, 14))) for _ in range(rng.randint(1, 3))]
        pairs.append((hyp, refs))
    return pairs


def item(pred: str, refs: list[str]) -> MetricInput:
    return MetricInput(sample_id="s", input="q", prediction=pred, references=tuple(refs))


# ---------- BLEU ----------

def test_tokenize_13a_splits_punctuation_but_keeps_decimals():
    assert tokenize_13a("It costs 3.50, right?") == ("It", "costs", "3.50", ",", "right", "?")
    assert tokenize_13a("Hello &amp; bye") == ("Hello", "&", "bye")
    assert tokenize_13a("2-3 years") == ("2", "-", "3", "years")


def test_bleu_identical_is_one_and_empty_is_zero():
    assert sentence_bleu("the cat sat on the mat", ["the cat sat on the mat"]) == pytest.approx(1.0)
    assert sentence_bleu("", ["the cat"]) == 0.0
    assert sentence_bleu("dog", ["the cat"]) == 0.0


def test_bleu_needs_references():
    with pytest.raises(ValueError, match="at least one reference"):
        sentence_bleu("x", [])


def test_bleu_clips_repeated_ngrams():
    # classic Papineni example: unigram precision is 2/7, not 7/7
    stats = segment_stats("the the the the the the the", ["the cat is on the mat"])
    assert stats.correct[0] == 2
    assert stats.total[0] == 7


def test_bleu_brevity_penalty_uses_closest_reference_length():
    stats = segment_stats("a b c", ["a b c d e f g h", "a b c d"])
    assert stats.ref_len == 4  # 4 is closer to 3 than 8 is
    tie = segment_stats("a b c", ["a b", "a b c d"])
    assert tie.ref_len == 2  # equal distance: shorter wins


def test_bleu_short_hypothesis_uses_effective_order():
    # a 2-token exact match has no 3- or 4-grams; effective order keeps it at 1.0
    assert sentence_bleu("New Delhi", ["New Delhi"]) == pytest.approx(1.0)
    # without effective order the missing orders zero it out
    stats = segment_stats("New Delhi", ["New Delhi"])
    assert bleu_from_stats(stats, smooth=False, effective_order=False) == 0.0


def test_bleu_stats_add_up():
    a = segment_stats("the cat", ["the cat"])
    b = segment_stats("a dog ran", ["a dog sat"])
    total = a + b
    assert total.hyp_len == 5
    assert total.correct[0] == a.correct[0] + b.correct[0]
    assert BleuStats() + a == a


def test_corpus_bleu_checks_lengths():
    with pytest.raises(ValueError, match="2 hypotheses but 1"):
        corpus_bleu(["a", "b"], [["a"]])


def test_bleu_metric_lowercase_option():
    assert get_metric("bleu").score(item("THE CAT", ["the cat"])) == 0.0
    assert get_metric("bleu", lowercase=True).score(item("THE CAT", ["the cat"])) == pytest.approx(1.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sentence_bleu_matches_sacrebleu(seed):
    sacrebleu = pytest.importorskip("sacrebleu")
    for hyp, refs in random_pairs(200, seed):
        expected = sacrebleu.sentence_bleu(hyp, refs).score / 100
        assert sentence_bleu(hyp, refs) == pytest.approx(expected, abs=1e-9), (hyp, refs)


def test_corpus_bleu_matches_sacrebleu():
    sacrebleu = pytest.importorskip("sacrebleu")
    pairs = [(h, r[:1]) for h, r in random_pairs(300, 7)]  # sacrebleu wants the same ref count per stream
    hyps = [h for h, _ in pairs]
    refs = [r for _, r in pairs]
    expected = sacrebleu.corpus_bleu(hyps, [[r[0] for r in refs]]).score / 100
    assert corpus_bleu(hyps, refs) == pytest.approx(expected, abs=1e-9)


# ---------- ROUGE ----------

def test_lcs_length_known_values():
    assert lcs_length("abcbdab", "bdcaba") == 4
    assert lcs_length([], ["a"]) == 0
    assert lcs_length(["a", "b"], ["a", "b"]) == 2


def test_rouge_l_examples():
    # LCS("police killed the gunman", "police kill the gunman") = 3 -> P = R = 3/4
    assert rouge_l("police kill the gunman", "police killed the gunman") == pytest.approx(0.75)
    assert rouge_l("", "anything") == 0.0
    assert rouge_l("!!!", "???") == 0.0  # both tokenize to nothing


def test_rouge_tokenizer_drops_non_alphanumerics():
    assert rouge_tokenize("It's 3.5-km, OK?") == ["it", "s", "3", "5", "km", "ok"]


def test_rouge_n_counts_and_validation():
    assert rouge_n("the cat the cat", "the cat", 1) == pytest.approx(2 * 0.5 * 1 / 1.5)
    assert rouge_n("a b", "a b", 3) == 0.0  # no trigrams on either side
    with pytest.raises(ValueError):
        rouge_n("a", "a", 0)
    with pytest.raises(ValueError):
        RougeNMetric(0)


def test_rouge_metrics_take_best_reference_and_have_names():
    m = get_metric("rouge_l")
    assert m.score(item("the cat sat", ["a dog", "the cat sat"])) == pytest.approx(1.0)
    assert get_metric("rouge_2").name == "rouge_2"


@pytest.mark.parametrize("seed", [0, 1])
def test_rouge_matches_rouge_score_package(seed):
    rouge_scorer = pytest.importorskip("rouge_score.rouge_scorer")
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=False)
    for hyp, refs in random_pairs(200, seed):
        ref = refs[0]
        expected = scorer.score(ref, hyp)  # note: rouge-score takes (target, prediction)
        assert rouge_n(hyp, ref, 1) == pytest.approx(expected["rouge1"].fmeasure, abs=1e-12)
        assert rouge_n(hyp, ref, 2) == pytest.approx(expected["rouge2"].fmeasure, abs=1e-12)
        assert rouge_l(hyp, ref) == pytest.approx(expected["rougeL"].fmeasure, abs=1e-12)


def test_scores_are_finite_on_degenerate_inputs():
    for pred, ref in [("", ""), (" ", "a"), ("a", " "), ("...", "...")]:
        for value in (sentence_bleu(pred, [ref]), rouge_l(pred, ref), rouge_n(pred, ref, 1)):
            assert math.isfinite(value) and 0.0 <= value <= 1.0
