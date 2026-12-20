import json
import re
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from llmeval import load_config, run_eval
from llmeval.experiment import plan_run, run_from_config
from llmeval.judges import JudgeCaller, JudgeError
from llmeval.metrics import MetricError, MetricInput, Requirement, check_requirements, get_metric
from llmeval.models import Completion, GenerationParams, ModelClient
from llmeval.rag import (
    AnswerRelevanceMetric,
    ContextPrecisionMetric,
    ContextRecallMetric,
    FaithfulnessMetric,
    LexicalChunkRelevance,
    LexicalClaimVerifier,
    LLMChunkRelevance,
    LLMClaimExtractor,
    LLMClaimVerifier,
    SentenceClaimExtractor,
    average_precision,
    quote_in_context,
    split_sentences,
)
from llmeval.rag.text import content_tokens, numbers
from llmeval.types import Sample

ROOT = Path(__file__).parent.parent


class FakeJudge(ModelClient):
    """Replies from a function of the prompt or from a queue; records every prompt."""

    def __init__(self, reply: Callable[[str], str] | list[str], max_concurrency: int | None = None) -> None:
        self.reply = reply
        self.name = "fake-judge"
        self.max_concurrency = max_concurrency
        self.prompts: list[str] = []
        self._lock = threading.Lock()

    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion:
        with self._lock:
            self.prompts.append(prompt)
            text = self.reply.pop(0) if isinstance(self.reply, list) else self.reply(prompt)
        return Completion(text=text, input_tokens=100, output_tokens=20)


def numbered_claims(prompt: str) -> list[str]:
    block = re.search(r"<claims>\n(.*?)\n</claims>", prompt, re.DOTALL).group(1)  # type: ignore[union-attr]
    return [re.sub(r"^\[\d+\] ", "", line) for line in block.splitlines()]


def context_of(prompt: str) -> str:
    return re.search(r"<context>\n(.*?)\n</context>", prompt, re.DOTALL).group(1)  # type: ignore[union-attr]


def oracle(prompt: str) -> str:
    """A fake judge that does every RAG task: splits on '. ', and calls a claim supported iff it's in the context."""
    if "Break the text below into atomic factual claims" in prompt:
        text = re.search(r"<text>\n(.*?)\n</text>", prompt, re.DOTALL).group(1)  # type: ignore[union-attr]
        if "don't know" in text:
            return json.dumps({"claims": []})
        return json.dumps({"claims": [c.strip(" .") for c in text.split(". ") if c.strip(" .")]})
    if "Check each numbered claim" in prompt:
        ctx = context_of(prompt)
        verdicts = []
        for i, claim in enumerate(numbered_claims(prompt), start=1):
            ok = claim.lower() in ctx.lower()
            verdicts.append({"claim": i, "reasoning": "r", "verdict": "supported" if ok else "not_found",
                             "evidence": claim if ok else ""})
        return json.dumps({"verdicts": verdicts})
    raise AssertionError(f"unexpected prompt: {prompt[:80]}")


def item(prediction: str, context: tuple[str, ...] = (), references: tuple[str, ...] = (),
         question: str = "q", sid: str = "s1") -> MetricInput:
    return MetricInput(sample_id=sid, input=question, prediction=prediction, references=references, context=context)


# --- text helpers --------------------------------------------------------------


@pytest.mark.parametrize("text, expected", [
    ("One. Two! Three?", ["One.", "Two!", "Three?"]),
    ("Dr. Smith met J. R. R. Tolkien. They talked.", ["Dr. Smith met J. R. R. Tolkien.", "They talked."]),
    ("It costs 3.5 dollars, e.g. a lot. Fine.", ["It costs 3.5 dollars, e.g. a lot.", "Fine."]),
    ("No. The wall is not visible.", ["No.", "The wall is not visible."]),
    ("See No. 5 for details. Done.", ["See No. 5 for details.", "Done."]),
    ("- first item\n- second item\n1. third item", ["first item", "second item", "third item"]),
    ('He said "stop." Then left.', ['He said "stop."', "Then left."]),
    ("", []),
    ("   \n  ", []),
])
def test_split_sentences(text, expected):
    assert split_sentences(text) == expected


def test_numbers_and_content_tokens():
    assert numbers("It has 1,200 rooms and 3.5 floors, built in 1998.") == {"1200", "3.5", "1998"}
    assert content_tokens("The cat is not on the mat") == ["cat", "not", "mat"]  # negation kept


@pytest.mark.parametrize("quote, found", [
    ("tallest man-made structure", True),
    ("TALLEST  man made Structure", True),       # case, punctuation and spacing ignored
    ("\u201copened in March 1889\u201d", True),  # curly quotes around the quote
    ("opened in ... until 1930", True),          # ellipsis: fragments in order
    ("until 1930 ... opened in", False),         # fragments out of order
    ("pened in March", False),                   # partial word
    ("opened in April 1889", False),
    ("", False),
    ("...", False),
])
def test_quote_in_context(quote, found):
    ctx = "The Eiffel Tower opened in March 1889. It was the tallest man-made structure until 1930."
    assert quote_in_context(quote, ctx) is found


# --- offline parts ---------------------------------------------------------------------


def test_sentence_extractor_drops_fragments():
    claims, usage = SentenceClaimExtractor().extract("q", "No. The wall is not visible. Sure!")
    assert claims == ["The wall is not visible."] and usage.calls == 0
    with pytest.raises(ValueError):
        SentenceClaimExtractor(min_words=0)


CTX = ("X, a company, was founded in 1989 by Jane Roe. X is profitable.",)


@pytest.mark.parametrize("claim, label, why", [
    ("X was founded in 1989 by Jane Roe.", "supported", "covers 100%"),
    ("X was founded in 1998 by Jane Roe.", "not_found", "number(s) 1998 not in that passage"),
    ("X is not profitable.", "not_found", "the claim is negated"),
    ("X was founded by Bob Smith.", "not_found", "covers 50%"),
])
def test_lexical_verifier(claim, label, why):
    [v], usage = LexicalClaimVerifier().verify([claim], CTX)
    assert v.label == label and why in v.reasoning and usage.calls == 0
    assert (v.evidence != "") is (label == "supported")


def test_lexical_verifier_rejects_negated_passage_for_affirmative_claim():
    [v], _ = LexicalClaimVerifier().verify(["The wall is visible from the Moon."],
                                           ["The wall is not visible from the Moon."])
    assert v.label == "not_found" and "passage is negated" in v.reasoning


def test_lexical_verifier_matches_across_adjacent_sentences_in_one_chunk_only():
    claim = "Eiffel's company built the tower designed by Koechlin."
    joined = ["Eiffel's company built the tower. It was designed by Koechlin."]
    [v], _ = LexicalClaimVerifier().verify([claim], joined)
    assert v.label == "supported"
    split = ["Eiffel's company built the tower.", "It was designed by Koechlin."]
    [v], _ = LexicalClaimVerifier().verify([claim], split)
    assert v.label == "not_found"  # pairs never cross chunk boundaries


def test_lexical_verifier_edge_cases():
    [v], _ = LexicalClaimVerifier().verify(["the of and"], CTX)
    assert v.label == "not_found" and "no content words" in v.reasoning
    [v], _ = LexicalClaimVerifier().verify(["X is profitable."], [])
    assert v.label == "not_found" and "empty" in v.reasoning
    for bad in (0.0, 1.5):
        with pytest.raises(ValueError):
            LexicalClaimVerifier(threshold=bad)


def test_lexical_chunk_relevance():
    chunks = ["Sydney is big.", "Canberra is the capital."]
    flags, _ = LexicalChunkRelevance().judge("q", "Canberra is the capital", chunks)
    assert flags == [False, True]
    assert LexicalChunkRelevance().judge("q", "the of", ["a"])[0] == [False]


@pytest.mark.parametrize("flags, ap", [
    ([True, False], 1.0), ([False, True], 0.5), ([False, False], 0.0), ([], 0.0),
    ([True, False, True], (1 + 2 / 3) / 2),
])
def test_average_precision(flags, ap):
    assert average_precision(flags) == pytest.approx(ap)


# --- LLM parts ------------------------------------------------------------------------


def test_llm_extractor_dedupes_and_skips_empty_text():
    judge = FakeJudge([json.dumps({"claims": ["A is B.", " ", "A is B.", "C is D."]})])
    ext = LLMClaimExtractor(JudgeCaller(judge))
    claims, usage = ext.extract("q", "some text")
    assert claims == ["A is B.", "C is D."] and usage.calls == 1 and usage.input_tokens == 100
    assert ext.extract("q", "   ") == ([], ext.extract("q", "")[1]) and len(judge.prompts) == 1


def test_llm_extractor_repairs_too_many_claims():
    judge = FakeJudge([json.dumps({"claims": ["a", "b", "c"]}), json.dumps({"claims": ["a", "b"]})])
    claims, usage = LLMClaimExtractor(JudgeCaller(judge), max_claims=2).extract("q", "text")
    assert claims == ["a", "b"] and usage.repairs == 1 and usage.calls == 2
    assert "return at most 2" in judge.prompts[1]


def verdicts(*labels: str, evidence: str = "", start: int = 1) -> str:
    return json.dumps({"verdicts": [{"claim": i, "reasoning": "r", "verdict": lab, "evidence": evidence}
                                    for i, lab in enumerate(labels, start=start)]})


def test_llm_verifier_batches_and_sorts_out_of_order_replies():
    reply = json.dumps({"verdicts": [{"claim": 2, "verdict": "not_found"}, {"claim": 1, "verdict": "contradicted",
                                                                            "evidence": None}]})
    judge = FakeJudge([reply, verdicts("supported")])
    out, usage = LLMClaimVerifier(JudgeCaller(judge), batch_size=2).verify(["c1", "c2", "c3"], ["ctx"])
    assert [(v.claim, v.label) for v in out] == [("c1", "contradicted"), ("c2", "not_found"), ("c3", "supported")]
    assert usage.calls == 2 and numbered_claims(judge.prompts[1]) == ["c3"]


def test_llm_verifier_repairs_bad_numbering_then_gives_up():
    judge = FakeJudge([verdicts("supported"), verdicts("supported", "supported")])
    _, usage = LLMClaimVerifier(JudgeCaller(judge)).verify(["c1", "c2"], ["ctx"])
    assert usage.repairs == 1 and "numbered 1 to 2" in judge.prompts[1]
    judge = FakeJudge([verdicts("supported", start=0), verdicts("supported", "supported", start=2)])
    with pytest.raises(JudgeError, match="got numbers \\[2, 3\\]"):
        LLMClaimVerifier(JudgeCaller(judge)).verify(["c1", "c2"], ["ctx"])


def test_llm_verifier_rejects_unknown_labels_via_repair():
    judge = FakeJudge([verdicts("partially"), verdicts("supported", evidence="ctx")])
    out, usage = LLMClaimVerifier(JudgeCaller(judge)).verify(["c1"], ["ctx"])
    assert out[0].label == "supported" and usage.repairs == 1


@pytest.mark.parametrize("policy, evidence, label, found", [
    ("count", "tallest structure", "supported", True),
    ("count", "a quote that is not there", "supported", False),
    ("reject", "a quote that is not there", "not_found", False),
    ("reject", "", "not_found", None),
    ("reject", "tallest structure", "supported", True),
])
def test_llm_verifier_checks_evidence_quotes(policy, evidence, label, found):
    judge = FakeJudge([verdicts("supported", evidence=evidence)])
    [v], _ = LLMClaimVerifier(JudgeCaller(judge), unquoted_support=policy).verify(["c"], ["The tallest structure."])
    assert v.label == label and v.evidence_found is found
    if label == "not_found":
        assert "downgraded" in v.reasoning


def test_llm_verifier_validates_settings():
    caller = JudgeCaller(FakeJudge([]))
    with pytest.raises(ValueError):
        LLMClaimVerifier(caller, batch_size=0)
    with pytest.raises(ValueError):
        LLMClaimVerifier(caller, unquoted_support="maybe")  # type: ignore[arg-type]


def test_llm_chunk_relevance_wants_real_booleans():
    bad = json.dumps({"verdicts": [{"passage": 1, "useful": "yes"}, {"passage": 2, "useful": False}]})
    good = json.dumps({"verdicts": [{"passage": 2, "useful": True}, {"passage": 1, "useful": False}]})
    judge = FakeJudge([bad, good])
    flags, usage = LLMChunkRelevance(JudgeCaller(judge)).judge("q", "ref", ["a", "b"])
    assert flags == [False, True] and usage.repairs == 1
    assert LLMChunkRelevance(JudgeCaller(judge)).judge("q", "ref", [])[0] == [] and len(judge.prompts) == 2


# --- metrics -----------------------------------------------------------------------------


def test_faithfulness_with_llm_parts_scores_supported_share_and_records_usage():
    metric = FaithfulnessMetric(FakeJudge(oracle))
    ctx = ("Paris is the capital of France. Paris has 2 million people.",)
    scores, details = metric.score_batch_with_details([item("Paris is the capital of France. Paris is huge.", ctx)])
    assert scores == [0.5]
    d = details[0]
    assert (d["n_claims"], d["n_supported"], d["n_not_found"]) == (2, 1, 1)
    assert d["judge_usage"] == {"calls": 2, "repairs": 0, "input_tokens": 200, "output_tokens": 40}
    assert d["claims"][0]["evidence_found"] is True


def test_contradicted_claims_count_against_faithfulness():
    judge = FakeJudge([json.dumps({"claims": ["a", "b"]}), verdicts("supported", "contradicted", evidence="ctx")])
    scores, details = FaithfulnessMetric(judge).score_batch_with_details([item("a. b", ("ctx",))])
    assert scores == [0.5] and details[0]["n_contradicted"] == 1


def test_faithfulness_no_claims_score_is_configurable():
    judge = FakeJudge(oracle)
    assert FaithfulnessMetric(judge).score(item("I don't know", ("ctx",))) == 1.0
    scores, details = FaithfulnessMetric(judge, no_claims_score=0.0).score_batch_with_details(
        [item("I don't know", ("ctx",))])
    assert scores == [0.0] and details[0]["no_claims"] is True
    with pytest.raises(ValueError, match="no_claims_score"):
        FaithfulnessMetric(judge, no_claims_score=2.0)


def test_unquoted_support_counts_in_details():
    judge = FakeJudge([json.dumps({"claims": ["a"]}), verdicts("supported", evidence="invented quote")])
    _, details = FaithfulnessMetric(judge).score_batch_with_details([item("a", ("ctx",))])
    assert details[0]["n_unverified_support"] == 1


def test_llm_parts_need_a_model_and_offline_parts_do_not():
    with pytest.raises(ValueError, match="extractor 'llm' needs a judge model"):
        FaithfulnessMetric()
    with pytest.raises(ValueError, match="verifier 'llm' needs a judge model"):
        FaithfulnessMetric(extractor="sentence")
    with pytest.raises(ValueError, match="relevance 'llm' needs a judge model"):
        ContextPrecisionMetric()
    with pytest.raises(ValueError, match="answer_relevance needs a judge model"):
        AnswerRelevanceMetric(embedder="hashing")
    with pytest.raises(TypeError, match="need a judge model"):
        FaithfulnessMetric(extractor="sentence", verifier="lexical", cache="/tmp/x.sqlite")
    with pytest.raises(ValueError, match="unknown verifier"):
        FaithfulnessMetric(extractor="sentence", verifier="nli")
    assert FaithfulnessMetric(extractor="sentence", verifier="lexical").client is None


def test_judge_failures_raise_or_score_zero():
    def broken(prompt: str) -> str:
        return "not json"

    metric = FaithfulnessMetric(FakeJudge(broken))
    with pytest.raises(MetricError, match="judge failed on 1 of 1"):
        metric.score_batch([item("a", ("ctx",))])
    scores, details = FaithfulnessMetric(FakeJudge(broken), on_error="zero").score_batch_with_details(
        [item("a", ("ctx",))])
    assert scores == [0.0] and "no valid reply" in details[0]["error"]


def test_metric_concurrency_respects_judge_cap():
    judge = FakeJudge(oracle, max_concurrency=1)
    metric = FaithfulnessMetric(judge, concurrency=8)
    items = [item(f"Fact {i}", ("Fact 1. Fact 2.",), sid=str(i)) for i in range(4)]
    assert metric.score_batch(items) == [0.0, 1.0, 1.0, 0.0]


def test_context_recall_reads_the_first_reference():
    metric = ContextRecallMetric(extractor="sentence", verifier="lexical")
    ctx = ("Canberra is the capital of Australia.",)
    assert metric.score(item("ignored", ctx, references=("Canberra is the capital of Australia.", "Sydney."))) == 1.0
    assert metric.score(item("ignored", ctx, references=("Sydney is the capital of Australia.",))) == 0.0


def test_context_precision_rewards_useful_chunks_first():
    metric = ContextPrecisionMetric(relevance="lexical")
    ref = ("Canberra is the capital of Australia.",)
    good = item("x", ("Canberra is the capital of Australia.", "Sydney is big."), ref)
    bad = item("x", ("Sydney is big.", "Canberra is the capital of Australia."), ref)
    scores, details = metric.score_batch_with_details([good, bad])
    assert scores == [1.0, 0.5] and details[1]["relevant"] == [False, True]


def questions(*qs: str, noncommittal: bool = False) -> str:
    return json.dumps({"questions": list(qs), "noncommittal": noncommittal})


def test_answer_relevance():
    q = "What is the capital of Australia?"
    judge = FakeJudge([questions(q, q), questions(noncommittal=True), questions("How tall is Everest?")])
    metric = AnswerRelevanceMetric(judge, n_questions=2, embedder="hashing")
    scores, details = metric.score_batch_with_details([
        item("Canberra.", question=q, sid="a"), item("I can't say.", question=q, sid="b"),
        item("Everest is 8849 m.", question=q, sid="c"), item("  ", question=q, sid="d"),
    ])
    assert scores[0] == pytest.approx(1.0) and scores[1] == 0.0 and scores[3] == 0.0
    assert 0.0 <= scores[2] < 0.5
    assert details[1]["noncommittal"] is True and details[3]["empty_answer"] is True
    assert len(judge.prompts) == 3  # the empty answer cost nothing


def test_answer_relevance_repairs_an_empty_question_list():
    judge = FakeJudge([questions(), questions("q")])
    assert AnswerRelevanceMetric(judge, embedder="hashing").score(item("an answer", question="q")) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        AnswerRelevanceMetric(judge, n_questions=0, embedder="hashing")


# --- registry, runner, configs ---------------------------------------------------------------


def test_registered_and_requirements_checked_before_any_call():
    metrics = {name: get_metric(name, **params) for name, params in [
        ("faithfulness", {"extractor": "sentence", "verifier": "lexical"}),
        ("context_recall", {"extractor": "sentence", "verifier": "lexical"}),
        ("context_precision", {"relevance": "lexical"}),
    ]}
    assert metrics["faithfulness"].requires == {Requirement.CONTEXT}
    with pytest.raises(ValueError, match=r"faithfulness needs context.*context_recall needs context"):
        check_requirements(metrics, [Sample(id="1", input="q", references=["r"])])
    assert isinstance(get_metric("answer_relevance", model="mock:j", embedder="hashing"), AnswerRelevanceMetric)


def test_run_eval_with_rag_metrics_saves_details():
    from llmeval.models import MockClient

    samples = [Sample(id="1", input="Capital?", references=["Canberra is the capital."],
                      context=["Canberra is the capital.", "Sydney is big."])]
    result = run_eval(MockClient(default="Canberra is the capital."), samples, metrics={
        "faith": FaithfulnessMetric(extractor="sentence", verifier="lexical"),
        "precision": ContextPrecisionMetric(relevance="lexical"),
    })
    assert result.aggregates == {"faith": 1.0, "precision": 1.0}
    assert result.samples[0].details["faith"]["n_supported"] == 1


def test_rag_mock_config_end_to_end(tmp_path):
    config = load_config(ROOT / "configs" / "rag_mock.yaml")
    assert plan_run(config).metrics == ["faithfulness", "context_recall", "context_precision", "f1"]
    record = run_from_config(config.model_copy(update={"output_dir": str(tmp_path)}))
    # Pinned on the hand-written fixture; see the comments in the config for what each sample tests.
    agg = record.result.aggregates
    assert agg["faithfulness"] == pytest.approx(0.4375)
    assert agg["context_recall"] == pytest.approx(0.9375)
    assert agg["context_precision"] == pytest.approx(0.8125)
    by_id = {s.sample_id: s.scores for s in record.result.samples}
    assert by_id["rag-3"]["faithfulness"] == 1.0  # faithful
    assert by_id["rag-1"]["faithfulness"] == 0.5  # 324 metres is not in the context
    assert by_id["rag-4"]["faithfulness"] == 0.0  # negation flipped
    assert by_id["rag-4"]["f1"] > 0.75            # ...which token F1 doesn't notice
