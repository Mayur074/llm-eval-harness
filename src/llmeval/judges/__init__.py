"""LLM-as-judge: rubric scoring (pointwise), A vs B comparison (pairwise), and agreement stats.

    from llmeval.judges import PointwiseJudge, PairwiseJudge, PairwiseItem
    judge = PointwiseJudge("openai:gpt-4o-mini", rubric="correctness", cache=".cache/judge.sqlite")
    result = run_eval(model, samples, metrics={"judge": judge, "f1": f1})
"""

from .agreement import cohen_kappa, percent_agreement
from .base import DEFAULT_JUDGE_PARAMS, JudgeCall, JudgeCaller, JudgeError, resolve_judge_client
from .bias import OrderEffect, order_effect
from .pairwise import (
    PairwiseItem,
    PairwiseJudge,
    PairwiseReply,
    PairwiseResult,
    PairwiseSummary,
    PairwiseVerdict,
    pair_runs,
    summarize,
)
from .parsing import JudgeParseError, extract_json, parse_reply
from .pointwise import PointwiseJudge, PointwiseReply, PointwiseVerdict
from .prompts import pairwise_prompt, pointwise_prompt, repair_prompt
from .rubric import BUILTIN_RUBRICS, CORRECTNESS, FAITHFULNESS, HELPFULNESS, Rubric, get_rubric

__all__ = [
    "BUILTIN_RUBRICS",
    "CORRECTNESS",
    "DEFAULT_JUDGE_PARAMS",
    "FAITHFULNESS",
    "HELPFULNESS",
    "JudgeCall",
    "JudgeCaller",
    "JudgeError",
    "JudgeParseError",
    "OrderEffect",
    "PairwiseItem",
    "PairwiseJudge",
    "PairwiseReply",
    "PairwiseResult",
    "PairwiseSummary",
    "PairwiseVerdict",
    "PointwiseJudge",
    "PointwiseReply",
    "PointwiseVerdict",
    "Rubric",
    "cohen_kappa",
    "extract_json",
    "get_rubric",
    "order_effect",
    "pair_runs",
    "pairwise_prompt",
    "parse_reply",
    "percent_agreement",
    "pointwise_prompt",
    "repair_prompt",
    "resolve_judge_client",
    "summarize",
]
