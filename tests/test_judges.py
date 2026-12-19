import json
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from llmeval import run_eval
from llmeval.config import RunConfigError, parse_config
from llmeval.experiment import plan_run, run_from_config
from llmeval.judges import (
    HELPFULNESS,
    JudgeCaller,
    JudgeError,
    PairwiseItem,
    PairwiseJudge,
    PointwiseJudge,
    PointwiseReply,
    pair_runs,
    summarize,
)
from llmeval.judges.pairwise import _coin
from llmeval.metrics import MetricError, MetricInput, Requirement, get_metric
from llmeval.models import CachedClient, Completion, DiskCache, GenerationParams, MockClient, ModelClient
from llmeval.store import load_run, save_run
from llmeval.types import RunResult, Sample, SampleResult

DATA = Path(__file__).parent.parent / "data" / "samples" / "capitals.jsonl"


class ScriptedJudge(ModelClient):
    """A fake judge model: replies come from a function of the prompt, or from a queue."""

    def __init__(self, reply: Callable[[str], str] | list[str], name: str = "fake-judge",
                 max_concurrency: int | None = None, delay: float = 0.0) -> None:
        self.reply = reply
        self.name = name
        self.max_concurrency = max_concurrency
        self.delay = delay
        self.prompts: list[str] = []
        self.params_seen: list[GenerationParams | None] = []
        self._lock = threading.Lock()
        self.in_flight = 0
        self.peak = 0

    def complete(self, prompt: str, params: GenerationParams | None = None) -> Completion:
        with self._lock:
            self.prompts.append(prompt)
            self.params_seen.append(params)
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            text = self.reply.pop(0) if isinstance(self.reply, list) else None
        try:
            if self.delay:
                time.sleep(self.delay)
            if text is None:
                text = self.reply(prompt)  # type: ignore[operator]
            return Completion(text=text, input_tokens=10, output_tokens=5)
        finally:
            with self._lock:
                self.in_flight -= 1


def verdict(score: int, why: str = "because") -> str:
    return json.dumps({"reasoning": why, "score": score})


def response_of(prompt: str) -> str:
    return re.search(r"<response>\n(.*?)\n</response>", prompt, re.DOTALL).group(1)  # type: ignore[union-attr]


def reference_of(prompt: str) -> str:
    return re.search(r"<reference_answer>\n(.*?)\n</reference_answer>", prompt, re.DOTALL).group(1)  # type: ignore


def grader(prompt: str) -> str:
    """Scores 5 if the response contains the reference, else 1."""
    return verdict(5 if reference_of(prompt).lower() in response_of(prompt).lower() else 1)


ITEM = MetricInput(sample_id="s1", input="Capital of France?", prediction="Paris", references=("Paris",))


# --- JudgeCaller ----------------------------------------------------------------


def test_caller_valid_reply_needs_one_call_and_uses_greedy_params():
    client = ScriptedJudge([verdict(4)])
    reply, call = JudgeCaller(client).ask("p", PointwiseReply)
    assert reply.score == 4 and call.repairs == 0 and len(client.prompts) == 1
    assert client.params_seen[0].temperature == 0.0
    assert call.input_tokens == 10 and call.output_tokens == 5 and call.cached is False


def test_caller_repairs_once_and_tells_the_judge_what_was_wrong():
    client = ScriptedJudge(["I'd say 4 out of 5", verdict(4)])
    reply, call = JudgeCaller(client).ask("ORIGINAL PROMPT", PointwiseReply)
    assert reply.score == 4 and call.repairs == 1
    repair = client.prompts[1]
    assert repair.startswith("ORIGINAL PROMPT")
    assert "I'd say 4 out of 5" in repair and "no JSON object found" in repair
    assert call.input_tokens == 20 and call.replies == ["I'd say 4 out of 5", verdict(4)]


def test_caller_gives_up_after_max_repairs():
    client = ScriptedJudge(["nope", "still nope", verdict(3)])
    with pytest.raises(JudgeError, match="after 2 attempt") as exc:
        JudgeCaller(client, max_repairs=1).ask("p", PointwiseReply)
    assert exc.value.replies == ["nope", "still nope"]
    assert len(client.prompts) == 2  # the third reply was never requested


def test_caller_with_no_repairs():
    with pytest.raises(JudgeError, match="after 1 attempt"):
        JudgeCaller(ScriptedJudge(["nope"]), max_repairs=0).ask("p", PointwiseReply)
    with pytest.raises(ValueError):
        JudgeCaller(ScriptedJudge([]), max_repairs=-1)


def test_semantic_check_failures_are_repaired_too():
    def in_range(r):
        if r.score > 5:
            raise ValueError("score 9 is outside the allowed range 1 to 5")

    client = ScriptedJudge([verdict(9), verdict(5)])
    reply, call = JudgeCaller(client).ask("p", PointwiseReply, in_range)
    assert reply.score == 5 and call.repairs == 1 and "outside the allowed range" in client.prompts[1]


def test_model_errors_become_judge_errors():
    def boom(prompt):
        raise TimeoutError("slow")

    with pytest.raises(JudgeError, match="TimeoutError: slow"):
        JudgeCaller(ScriptedJudge(boom)).ask("p", PointwiseReply)


def test_cached_flag_is_true_only_if_every_call_was_cached(tmp_path):
    inner = ScriptedJudge(lambda p: verdict(3))
    client = CachedClient(inner, DiskCache(tmp_path / "c.sqlite"))
    _, first = JudgeCaller(client).ask("p", PointwiseReply)
    _, second = JudgeCaller(client).ask("p", PointwiseReply)
    assert first.cached is False and second.cached is True and len(inner.prompts) == 1


# --- PointwiseJudge ----------------------------------------------------------


def test_requires_follows_the_rubric():
    fake = ScriptedJudge([])
    assert PointwiseJudge(fake, "correctness").requires == {Requirement.REFERENCES}
    assert PointwiseJudge(fake, "faithfulness").requires == {Requirement.CONTEXT}
    assert PointwiseJudge(fake, "helpfulness").requires == frozenset()


def test_pointwise_scores_are_normalised_and_explained():
    judge = PointwiseJudge(ScriptedJudge([verdict(4, "close enough")]), "correctness")
    scores, details = judge.score_batch_with_details([ITEM])
    assert scores == [0.75]
    assert details == [{"score": 4, "reasoning": "close enough", "repairs": 0}]


@pytest.mark.parametrize("bad", ['{"reasoning": "x", "score": true}', '{"reasoning": "x", "score": 3.5}',
                                 '{"reasoning": "", "score": 3}', '{"reasoning": "x", "score": 0}'])
def test_invalid_scores_are_sent_back_for_repair(bad):
    client = ScriptedJudge([bad, verdict(2)])
    v = PointwiseJudge(client, "correctness").judge(ITEM)
    assert v.score == 2 and v.repairs == 1


def test_pointwise_accepts_string_and_float_integers():
    for raw in ('{"reasoning": "x", "score": "4"}', '{"reasoning": "x", "score": 4.0}'):
        assert PointwiseJudge(ScriptedJudge([raw]), "correctness").judge(ITEM).score == 4


def test_judge_failure_raises_by_default_with_sample_ids():
    judge = PointwiseJudge(ScriptedJudge(lambda p: "no idea"), "correctness")
    items = [ITEM, ITEM.model_copy(update={"sample_id": "s2"})]
    with pytest.raises(MetricError, match=r"failed on 2 of 2 sample\(s\) \('s1', 's2'\).*on_error: zero"):
        judge.score_batch(items)


def test_on_error_zero_scores_failures_and_records_why():
    replies = {"good": verdict(5), "bad": "???"}
    judge = PointwiseJudge(ScriptedJudge(lambda p: replies[response_of(p)]), "correctness", on_error="zero")
    items = [ITEM.model_copy(update={"sample_id": "1", "prediction": "good"}),
             ITEM.model_copy(update={"sample_id": "2", "prediction": "bad"})]
    scores, details = judge.score_batch_with_details(items)
    assert scores == [1.0, 0.0]
    assert details[1]["score"] is None and "no valid reply" in details[1]["error"] and details[1]["repairs"] == 1


def test_constructor_validation():
    with pytest.raises(ValueError, match="on_error"):
        PointwiseJudge(ScriptedJudge([]), on_error="skip")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="concurrency"):
        PointwiseJudge(ScriptedJudge([]), concurrency=0)
    with pytest.raises(TypeError, match="only apply when"):
        PointwiseJudge(ScriptedJudge([]), cache="x.sqlite")
    with pytest.raises(TypeError, match="spec string or a ModelClient"):
        PointwiseJudge(42)  # type: ignore[arg-type]


def test_batch_keeps_order_under_concurrency_and_respects_client_cap():
    items = [ITEM.model_copy(update={"sample_id": str(i), "prediction": f"answer {i % 5 + 1}"}) for i in range(40)]

    def by_answer(prompt):
        return verdict(int(response_of(prompt).split()[-1]))

    fast = ScriptedJudge(by_answer, delay=0.002)
    scores = PointwiseJudge(fast, "correctness", concurrency=8).score_batch(items)
    assert scores == [(i % 5) / 4 for i in range(40)]
    assert fast.peak > 1

    capped = ScriptedJudge(by_answer, max_concurrency=1, delay=0.001)
    PointwiseJudge(capped, "correctness", concurrency=8).score_batch(items[:10])
    assert capped.peak == 1


def test_judge_in_run_eval_saves_rationales(tmp_path):
    samples = [Sample(id="1", input="Capital of France?", references=["Paris"]),
               Sample(id="2", input="Capital of Japan?", references=["Tokyo"])]
    model = MockClient({"Capital of France?": "It is Paris.", "Capital of Japan?": "Kyoto"})
    judge = PointwiseJudge(ScriptedJudge(grader), "correctness")
    result = run_eval(model, samples, metrics={"judge": judge, "f1": get_metric("f1")})
    assert [r.scores["judge"] for r in result.samples] == [1.0, 0.0]
    assert result.aggregates["judge"] == 0.5
    assert result.samples[0].details["judge"]["score"] == 5
    assert "f1" not in result.samples[0].details  # metrics without details add nothing


def test_failed_generations_are_not_sent_to_the_judge():
    class Failing(ModelClient):
        name = "failing"

        def complete(self, prompt, params=None):
            if "Japan" in prompt:
                raise TimeoutError("x")
            return Completion(text="Paris")

    judge_model = ScriptedJudge(grader)
    samples = [Sample(id="1", input="Capital of France?", references=["Paris"]),
               Sample(id="2", input="Capital of Japan?", references=["Tokyo"])]
    result = run_eval(Failing(), samples, metrics={"judge": PointwiseJudge(judge_model, "correctness")})
    assert len(judge_model.prompts) == 1
    assert result.samples[1].scores["judge"] == 0.0 and result.samples[1].details == {}


# --- configs -----------------------------------------------------------------

MOCK_JUDGE = {"name": "judge", "as": "correctness_judge",
              "params": {"model": "mock:judge", "rubric": "correctness",
                         "default": verdict(4, "matches the reference")}}


def judge_config(**changes):
    raw = {"name": "t", "model": {"spec": "mock:m", "kwargs": {"default": "Paris"}},
           "dataset": {"path": str(DATA)}, "metrics": ["exact_match", MOCK_JUDGE], **changes}
    return parse_config(raw, Path("."))


def test_judge_from_config_runs_and_round_trips_details(tmp_path):
    record = run_from_config(judge_config(output_dir=str(tmp_path)))
    assert record.result.aggregates["correctness_judge"] == 0.75
    run_dir = save_run(record)
    loaded = load_run(run_dir)
    assert loaded.result.samples[0].details["correctness_judge"]["reasoning"] == "matches the reference"


def test_plan_run_validates_judge_config_without_calling_it(monkeypatch):
    calls = []
    monkeypatch.setattr(MockClient, "complete", lambda self, prompt, params=None: calls.append(prompt))
    plan = plan_run(judge_config())
    assert plan.metrics == ["exact_match", "correctness_judge"] and calls == []
    bad = {**MOCK_JUDGE, "params": {**MOCK_JUDGE["params"], "rubric": "tone"}}
    with pytest.raises(RunConfigError, match=r"metric 'judge': bad params .*unknown rubric 'tone'"):
        plan_run(judge_config(metrics=[bad]))


def test_config_rejects_credentials_in_metric_params():
    bad = {**MOCK_JUDGE, "params": {**MOCK_JUDGE["params"], "api_key": "sk-123"}}
    with pytest.raises(RunConfigError, match="credentials"):
        judge_config(metrics=[bad])


def test_judge_cache_and_concurrency_do_not_change_config_hash():
    base = judge_config().config_hash()
    tuned = {**MOCK_JUDGE, "params": {**MOCK_JUDGE["params"], "cache": "/tmp/j.sqlite", "concurrency": 16}}
    assert judge_config(metrics=["exact_match", tuned]).config_hash() == base
    other = {**MOCK_JUDGE, "params": {**MOCK_JUDGE["params"], "rubric": "helpfulness"}}
    assert judge_config(metrics=["exact_match", other]).config_hash() != base


def test_judge_rate_limit_and_retry_from_yaml_dicts():
    judge = get_metric("judge", model="mock:j", rate_limit={"requests_per_minute": 60}, retry={"max_attempts": 2})
    assert judge.client.name.startswith("mock")


# --- PairwiseJudge -----------------------------------------------------------


def shown(prompt: str, tag: str) -> str:
    return re.search(rf"<{tag}>\n(.*?)\n</{tag}>", prompt, re.DOTALL).group(1)  # type: ignore[union-attr]


def pick(label: str) -> Callable[[str], str]:
    return lambda p: json.dumps({"reasoning": "r", "winner": label})


def prefers_longer(prompt: str) -> str:
    a, b = shown(prompt, "response_a"), shown(prompt, "response_b")
    return json.dumps({"reasoning": "r", "winner": "A" if len(a) > len(b) else "B" if len(b) > len(a) else "tie"})


PAIR = PairwiseItem(sample_id="p1", input="q", a="short", b="a much longer answer")


def test_consistent_judge_maps_display_order_back_to_caller_sides():
    client = ScriptedJudge(prefers_longer)
    res = PairwiseJudge(client, "helpfulness").compare(PAIR)
    assert res.winner == "b" and res.consistent is True
    assert [v.first for v in res.verdicts] == ["a", "b"]
    assert [v.winner for v in res.verdicts] == ["b", "b"]
    # second call really did show b first
    assert shown(client.prompts[1], "response_a") == "a much longer answer"


def test_position_biased_judge_is_caught_and_scored_as_tie():
    res = PairwiseJudge(ScriptedJudge(pick("A")), "helpfulness").compare(PAIR)
    assert res.winner == "tie" and res.consistent is False
    assert all(v.picked_first for v in res.verdicts)
    s = summarize([res])
    assert s.first_position_rate == 1.0 and s.consistency == 0.0 and s.win_rate_a == 0.5


def test_fixed_order_exposes_the_bias_instead_of_removing_it():
    res = PairwiseJudge(ScriptedJudge(pick("A")), "helpfulness", order="fixed").compare(PAIR)
    assert res.winner == "a" and res.consistent is None and len(res.verdicts) == 1


def test_random_order_is_seeded_per_sample_and_roughly_balanced():
    ids = [f"s{i}" for i in range(400)]
    flips = [_coin(0, i) for i in ids]
    assert flips == [_coin(0, i) for i in ids]
    assert 160 < sum(flips) < 240
    assert flips != [_coin(1, i) for i in ids]
    judge = PairwiseJudge(ScriptedJudge(prefers_longer), "helpfulness", order="random", seed=3)
    for sid in ("x", "y", "z", "w"):
        res = judge.compare(PAIR.model_copy(update={"sample_id": sid}))
        assert res.winner == "b" and len(res.verdicts) == 1


@pytest.mark.parametrize("label, expected", [("a", "a"), (" B ", "b"), ("Tie", "tie"), ("TIE", "tie")])
def test_winner_label_normalisation(label, expected):
    res = PairwiseJudge(ScriptedJudge(pick(label)), "helpfulness", order="fixed").compare(PAIR)
    assert res.winner == expected


def test_invalid_winner_is_repaired_then_reported():
    client = ScriptedJudge([json.dumps({"reasoning": "r", "winner": "both"}), json.dumps({"reasoning": "r",
                                                                                          "winner": "C"})])
    res = PairwiseJudge(client, "helpfulness", order="fixed").compare(PAIR)
    assert res.winner is None and "no valid reply" in (res.error or "")
    assert summarize([res]).n_errors == 1 and summarize([res]).win_rate_a is None


def test_error_on_second_order_keeps_the_first_verdict_for_debugging():
    client = ScriptedJudge([json.dumps({"reasoning": "r", "winner": "A"}), "x", "y"])
    res = PairwiseJudge(client, "helpfulness").compare(PAIR)
    assert res.error and len(res.verdicts) == 1


def test_summary_counts():
    judge = PairwiseJudge(ScriptedJudge(prefers_longer), "helpfulness", concurrency=4)
    items = [PairwiseItem(sample_id="1", input="q", a="longer one", b="short"),
             PairwiseItem(sample_id="2", input="q", a="x", b="yyyy"),
             PairwiseItem(sample_id="3", input="q", a="same", b="same"),
             PairwiseItem(sample_id="4", input="q", a="zzzzzz", b="z")]
    s = summarize(judge.compare_batch(items))
    assert (s.wins_a, s.wins_b, s.ties, s.n_errors) == (2, 1, 1, 0)
    assert s.win_rate_a == pytest.approx(2.5 / 4)
    assert s.consistency == 1.0
    assert s.first_position_rate == 0.5  # a length-only judge has no position preference
    assert s.n_verdicts == 8


def test_pairwise_prompt_uses_rubric_inputs():
    client = ScriptedJudge(pick("tie"))
    item = PAIR.model_copy(update={"references": ("ref",), "context": ("ctx",)})
    PairwiseJudge(client, "correctness", order="fixed").compare(item)
    assert "<reference_answer>" in client.prompts[0] and "<context>" not in client.prompts[0]
    PairwiseJudge(client, HELPFULNESS, order="fixed").compare(item)
    assert "<reference_answer>" not in client.prompts[1]


def test_pairwise_constructor_validation():
    with pytest.raises(ValueError, match="order"):
        PairwiseJudge(ScriptedJudge([]), order="sometimes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="concurrency"):
        PairwiseJudge(ScriptedJudge([]), concurrency=True)  # type: ignore[arg-type]


# --- pairing runs --------------------------------------------------------------


def run_of(name: str, outputs: dict[str, str], errors: frozenset[str] = frozenset()) -> RunResult:
    samples = [SampleResult(sample_id=i, input=f"q{i}", output=o, references=[f"r{i}"], scores={},
                            error="boom" if i in errors else None) for i, o in outputs.items()]
    return RunResult(model_name=name, dataset_name="d", samples=samples, aggregates={})


def test_pair_runs_matches_ids_and_skips_errors():
    a = run_of("a", {"1": "a1", "2": "a2", "3": "a3"}, errors=frozenset({"2"}))
    b = run_of("b", {"3": "b3", "1": "b1", "4": "b4"})
    items = pair_runs(a, b, samples=[Sample(id="1", input="q1", context=["c1"])])
    assert [(i.sample_id, i.a, i.b) for i in items] == [("1", "a1", "b1"), ("3", "a3", "b3")]
    assert items[0].references == ("r1",) and items[0].context == ("c1",) and items[1].context == ()


def test_pair_runs_rejects_unrelated_runs():
    with pytest.raises(ValueError, match="no sample ids in common"):
        pair_runs(run_of("a", {"1": "x"}), run_of("b", {"2": "y"}))
    b = run_of("b", {"1": "y"})
    b.samples[0].input = "different question"
    with pytest.raises(ValueError, match="different input"):
        pair_runs(run_of("a", {"1": "x"}), b)
