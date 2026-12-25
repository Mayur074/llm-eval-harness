"""Experiment 2: do the harness's metrics agree with people? Measured on SummEval.

Data: SummEval (Fabbri et al., 2021) as distributed in the G-Eval repository
(https://github.com/nlpyang/geval), pinned to one commit and checked by sha256.
16 summarization systems each summarised the same 100 CNN/DailyMail articles.
Every summary has expert ratings (mean of 3 experts, 1 to 5) for coherence,
consistency, fluency and relevance, and one reference summary.

The same repository publishes G-Eval's GPT-4 outputs on all 1,600 summaries:
20 sampled scores per summary per dimension. They are used as the LLM-judge
column, so the judge comparison needs no model calls. G-Eval scores a summary
by the mean of its 20 samples; the script also scores it by the first sample
alone, which is what one judge call at temperature > 0 would give.

Metrics computed here with the harness's own metric classes: ROUGE-1/2/L,
BLEU, token F1, embedding similarity with the offline hashing embedder,
faithfulness with the offline sentence extractor and lexical verifier
(context = the source article), plus two controls: summary length in words, and the share of the summary's
bigrams copied from the source (extractiveness). A metric that tracks people
no better than length is not measuring quality, and one that tracks them only
as well as copying may be measuring copying.

Correlations (see `llmeval.stats.correlation`): summary level (per article,
across the 16 systems, averaged over articles) and system level (16 system
means), with bootstrap intervals that resample both systems and articles, and
paired permutation tests between metrics, Holm-adjusted.

    python scripts/summeval_correlation.py --download --out experiments/summeval_metric_correlation/results.json
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import logging
import platform
import re
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from llmeval.metrics import EmbeddingSimilarityMetric, MetricInput, get_metric
from llmeval.rag.text import tokens
from llmeval.stats import holm_adjust
from llmeval.stats.correlation import (
    CorrelationLevel,
    CorrelationMethod,
    ResampleUnit,
    compare_correlations,
    level_correlation,
    meta_correlation,
)

log = logging.getLogger("summeval_correlation")

COMMIT = "6f84404ce4503d2ba0cde0293c5d402ecf2976a8"
BASE_URL = f"https://raw.githubusercontent.com/nlpyang/geval/{COMMIT}/"
DIMENSIONS = ("coherence", "consistency", "fluency", "relevance")
JUDGE_FILES = {"coherence": "results/gpt4_coh_detailed.json", "consistency": "results/gpt4_con_detailed.json",
               "fluency": "results/gpt4_flu_detailed.json", "relevance": "results/gpt4_rel_detailed.json"}
FILES = {
    "data/summeval.json": "b109068754e58722f7e50f1bef70cf121eb34c9015fc3486f51bc5b8e3e3ec81",
    "results/gpt4_coh_detailed.json": "bec62a6a8408b7f0c7a55a665d8c9a44b97eecf671bf0b4319284b192d218508",
    "results/gpt4_con_detailed.json": "e09609ab249fc6aa2e4f11b7c16d7531b7036b163c8251e54a04ce4c3efa76ed",
    "results/gpt4_flu_detailed.json": "4f08454a9ac1c3c58f6e4d067a00ed37d83d4de2206b010d8a1ba6ef18ceae7d",
    "results/gpt4_rel_detailed.json": "c222933ff5ba552bb9ec3d2b495022a89b8019cf246710988a4e49804d47585a",
}
# G-Eval paper, Table 1 (summary-level Spearman / Kendall), https://arxiv.org/abs/2303.16634, for the
# reproduction check. Their ROUGE was not computed with this code or necessarily the same references.
PUBLISHED = {
    "rouge_1": {"coherence": (0.167, 0.126), "consistency": (0.160, 0.130), "fluency": (0.115, 0.094),
                "relevance": (0.326, 0.252)},
    "rouge_2": {"coherence": (0.184, 0.139), "consistency": (0.187, 0.155), "fluency": (0.159, 0.128),
                "relevance": (0.290, 0.219)},
    "rouge_l": {"coherence": (0.128, 0.099), "consistency": (0.115, 0.092), "fluency": (0.105, 0.084),
                "relevance": (0.311, 0.237)},
    "judge_mean20": {"coherence": (0.582, 0.457), "consistency": (0.507, 0.425), "fluency": (0.455, 0.378),
                     "relevance": (0.547, 0.433)},
}
CHEAP_METRICS = ("rouge_1", "rouge_2", "rouge_l", "bleu", "f1", "embedding_hashing", "faithfulness_lexical")
CONTROL = "length_words"
EXTRACTIVE = "source_bigram_overlap"
_SCORE_RE = re.compile(r"^ ?([\d.]+)")


def source_bigram_overlap(summary: str, source: str) -> float:
    """Share of the summary's word bigrams that also occur in the source (1.0 = fully copied).

    A control for extractiveness: a check that rewards copying will track this.
    Uses the same tokenizer as the lexical faithfulness check.
    """
    words, src = tokens(summary), tokens(source)
    grams = list(itertools.pairwise(words))
    if not grams:
        return 1.0
    have = set(itertools.pairwise(src))
    return sum(g in have for g in grams) / len(grams)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(data_dir: Path) -> None:
    for name in FILES:
        target = data_dir / name
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            log.info("downloading %s", name)
            urllib.request.urlretrieve(BASE_URL + name, target)


def verify_files(data_dir: Path) -> None:
    for name, digest in FILES.items():
        path = data_dir / name
        if not path.exists():
            raise SystemExit(f"{path} is missing; run with --download first")
        if sha256(path) != digest:
            raise SystemExit(f"{path} does not match the pinned sha256; upstream data changed")


def parse_judge_score(text: str) -> float | None:
    """G-Eval's own parsing rule (a number at the start of the reply); None when there is none."""
    match = _SCORE_RE.search(text)
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


@dataclass
class Grid:
    """Everything on a (system, article) grid; arrays are shaped (n_systems, n_docs)."""

    systems: list[str]
    docs: list[str]
    sources: dict[str, str]
    references: dict[str, str]
    outputs: dict[tuple[str, str], str]
    human: dict[str, np.ndarray]

    def index(self) -> list[tuple[int, int, str, str]]:
        return [(i, j, s, d) for i, s in enumerate(self.systems) for j, d in enumerate(self.docs)]


def build_grid(rows: Sequence[dict[str, Any]]) -> Grid:
    """Check the rows form a complete grid with no duplicates, and lay the human scores out on it."""
    systems = sorted({r["system_id"] for r in rows})
    docs = sorted({r["doc_id"] for r in rows})
    seen: set[tuple[str, str]] = set()
    for r in rows:
        key = (r["system_id"], r["doc_id"])
        if key in seen:
            raise ValueError(f"duplicate summary for system {key[0]} on document {key[1]}")
        seen.add(key)
    if len(seen) != len(systems) * len(docs):
        raise ValueError(f"incomplete grid: {len(seen)} summaries for {len(systems)} systems x {len(docs)} documents")
    si, di = {s: i for i, s in enumerate(systems)}, {d: j for j, d in enumerate(docs)}
    human = {dim: np.zeros((len(systems), len(docs))) for dim in DIMENSIONS}
    for r in rows:
        scores = r["scores"] if isinstance(r["scores"], dict) else ast.literal_eval(r["scores"])
        for dim in DIMENSIONS:
            human[dim][si[r["system_id"]], di[r["doc_id"]]] = float(scores[dim])
    return Grid(systems=systems, docs=docs,
                sources={r["doc_id"]: r["source"] for r in rows},
                references={r["doc_id"]: r["reference"] for r in rows},
                outputs={(r["system_id"], r["doc_id"]): r["system_output"] for r in rows},
                human=human)


def judge_scores(grid: Grid, rows: Sequence[dict[str, Any]], dim: str) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Mean-of-20 and first-sample judge grids for one dimension.

    Unparseable samples are dropped from the mean (G-Eval's script counts them as 0; there are
    few, and the count is reported). A summary whose first sample is unparseable gets the
    first parseable one.
    """
    si, di = {s: i for i, s in enumerate(grid.systems)}, {d: j for j, d in enumerate(grid.docs)}
    mean20 = np.full((len(grid.systems), len(grid.docs)), np.nan)
    single = mean20.copy()
    n_samples = n_bad = n_human_mismatch = 0
    for r in rows:
        i, j = si[r["system_id"]], di[r["doc_id"]]
        responses = r["all_responses"]
        if isinstance(responses, str):
            responses = ast.literal_eval(responses)
        parsed = [parse_judge_score(x) for x in responses]
        good = [p for p in parsed if p is not None]
        n_samples += len(parsed)
        n_bad += len(parsed) - len(good)
        if not good:
            raise ValueError(f"no parseable judge score for {r['system_id']} / {r['doc_id']} ({dim})")
        mean20[i, j] = float(np.mean(good))
        single[i, j] = good[0]
        scores = r["scores"] if isinstance(r["scores"], dict) else ast.literal_eval(r["scores"])
        n_human_mismatch += int(abs(float(scores[dim]) - float(grid.human[dim][i, j])) > 1e-9)
    if np.isnan(mean20).any():
        raise ValueError(f"judge file for {dim} does not cover the whole grid")
    return {"judge_mean20": mean20, "judge_single": single}, {
        "samples": n_samples, "unparseable": n_bad, "human_score_mismatches": n_human_mismatch}


def score_with_harness(grid: Grid) -> dict[str, np.ndarray]:
    """Dimension-independent metrics, computed with llmeval's metric classes."""
    cells = grid.index()
    items = [MetricInput(sample_id=f"{s}|{d}", input=grid.sources[d], prediction=grid.outputs[(s, d)],
                         references=(grid.references[d],), context=(grid.sources[d],)) for _, _, s, d in cells]
    metrics: dict[str, Callable[[], Any]] = {
        "rouge_1": lambda: get_metric("rouge_1"),
        "rouge_2": lambda: get_metric("rouge_2"),
        "rouge_l": lambda: get_metric("rouge_l"),
        "bleu": lambda: get_metric("bleu"),
        "f1": lambda: get_metric("f1"),
        "embedding_hashing": lambda: EmbeddingSimilarityMetric(embedder="hashing"),
        "faithfulness_lexical": lambda: get_metric("faithfulness", extractor="sentence", verifier="lexical",
                                                   concurrency=1),
    }
    shape = (len(grid.systems), len(grid.docs))
    out: dict[str, np.ndarray] = {}
    for name, make in metrics.items():
        t0 = time.perf_counter()
        values = make().score_batch(items)
        grid_values = np.zeros(shape)
        for (i, j, _, _), v in zip(cells, values, strict=True):
            grid_values[i, j] = v
        out[name] = grid_values
        log.info("scored %-22s %.1fs  mean %.3f", name, time.perf_counter() - t0, grid_values.mean())
    length = np.zeros(shape)
    extractive = np.zeros(shape)
    for i, j, s, d in cells:
        length[i, j] = len(grid.outputs[(s, d)].split())
        extractive[i, j] = source_bigram_overlap(grid.outputs[(s, d)], grid.sources[d])
    out[CONTROL] = length
    out[EXTRACTIVE] = extractive
    return out


def correlation_table(scores: dict[str, np.ndarray], human: np.ndarray, *, n_boot: int, seed: int) -> dict[str, Any]:
    specs: list[tuple[str, CorrelationLevel, CorrelationMethod, ResampleUnit]] = [
        ("summary_kendall", "summary", "kendall", "both"),
        ("summary_spearman", "summary", "spearman", "both"),
        ("summary_kendall_inputs_only", "summary", "kendall", "inputs"),
        ("system_kendall", "system", "kendall", "both"),
        ("system_pearson", "system", "pearson", "both"),
    ]
    table: dict[str, Any] = {}
    for name, grid_values in scores.items():
        row: dict[str, Any] = {}
        for key, level, method, resample in specs:
            r = meta_correlation(grid_values, human, level=level, method=method, resample=resample,
                                 n_resamples=n_boot, seed=seed)
            row[key] = {"estimate": r.estimate, "ci": [r.interval.low, r.interval.high],
                        "n_inputs_used": r.n_inputs_used, "n_invalid": r.interval.n_invalid}
        table[name] = row
    return table


def comparisons(scores: dict[str, np.ndarray], human: np.ndarray, pairs: Sequence[tuple[str, str]], *,
                level: CorrelationLevel, n_boot: int, n_perm: int, seed: int) -> list[dict[str, Any]]:
    out = []
    for a, b in pairs:
        c = compare_correlations(scores[a], scores[b], human, level=level, method="kendall",
                                 n_resamples=n_boot, n_permutations=n_perm, seed=seed)
        # Same comparison with the systems held fixed: the question the permutation test answers.
        fixed = compare_correlations(scores[a], scores[b], human, level=level, method="kendall",
                                     resample="inputs", n_resamples=n_boot, n_permutations=1, seed=seed)
        out.append({"a": a, "b": b, "level": level, "kendall_a": c.estimate_a, "kendall_b": c.estimate_b,
                    "difference": c.difference.estimate, "ci": [c.difference.low, c.difference.high],
                    "ci_inputs_only": [fixed.difference.low, fixed.difference.high], "p": c.p_value})
    adjusted = holm_adjust([x["p"] for x in out])
    for x, p in zip(out, adjusted, strict=True):
        x["p_holm"] = p
    return out


def reproduction_check(scores: dict[str, np.ndarray], human: np.ndarray, dim: str) -> dict[str, Any]:
    """Our summary-level Spearman/Kendall next to G-Eval's Table 1, computed their way."""
    out = {}
    for name, published in PUBLISHED.items():
        rho = level_correlation(scores[name], human, level="summary", method="spearman")
        tau = level_correlation(scores[name], human, level="summary", method="kendall")
        out[name] = {"ours": [rho, tau], "published": list(published[dim])}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data/external/geval"))
    ap.add_argument("--download", action="store_true", help="fetch the pinned files if missing")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="write the results as JSON here")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.download:
        download(args.data_dir)
    verify_files(args.data_dir)
    t0 = time.perf_counter()
    rows = json.loads((args.data_dir / "data/summeval.json").read_text())
    grid = build_grid(rows)
    log.info("SummEval: %d systems x %d documents", len(grid.systems), len(grid.docs))
    base = score_with_harness(grid)

    results: dict[str, Any] = {}
    for dim in DIMENSIONS:
        judge_rows = json.loads((args.data_dir / JUDGE_FILES[dim]).read_text())
        judge, judge_info = judge_scores(grid, judge_rows, dim)
        scores = {**base, **judge}
        human = grid.human[dim]
        table = correlation_table(scores, human, n_boot=args.n_boot, seed=args.seed)
        best_cheap = max(CHEAP_METRICS, key=lambda m: table[m]["summary_kendall"]["estimate"])
        pairs = [(CONTROL, m) for m in CHEAP_METRICS]
        pairs += [(EXTRACTIVE, "faithfulness_lexical"), (EXTRACTIVE, "judge_mean20")]
        pairs += [(best_cheap, "judge_mean20"), ("judge_single", "judge_mean20"), (best_cheap, "judge_single")]
        tests = comparisons(scores, human, pairs, level="summary", n_boot=args.n_boot, n_perm=args.n_perm,
                            seed=args.seed)
        system_tests = comparisons(scores, human, [(best_cheap, "judge_mean20"), (CONTROL, best_cheap)],
                                   level="system", n_boot=args.n_boot, n_perm=args.n_perm, seed=args.seed)
        results[dim] = {
            "judge_parsing": judge_info, "correlations": table, "best_cheap_metric": best_cheap,
            "summary_level_tests": tests, "system_level_tests": system_tests,
            "reproduction": reproduction_check(scores, human, dim),
            "human_mean": float(human.mean()),
            "docs_with_constant_human_score": int(np.sum(np.ptp(human, axis=0) == 0)),
        }
        log.info("%s: best cheap metric %s (summary Kendall %.3f), judge mean-of-20 %.3f, single %.3f, length %.3f",
                 dim, best_cheap, table[best_cheap]["summary_kendall"]["estimate"],
                 table["judge_mean20"]["summary_kendall"]["estimate"],
                 table["judge_single"]["summary_kendall"]["estimate"],
                 table[CONTROL]["summary_kendall"]["estimate"])

    # How strongly the dimension-independent metrics track length, pooled over all summaries.
    length_tracking = {m: level_correlation(base[m], base[CONTROL], level="summary", method="kendall")
                       for m in CHEAP_METRICS}
    extractive_tracking = {m: level_correlation(base[m], base[EXTRACTIVE], level="summary", method="kendall")
                           for m in CHEAP_METRICS}
    elapsed = time.perf_counter() - t0
    log.info("done in %.1fs", elapsed)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": {"name": "SummEval (via G-Eval repository)", "url": BASE_URL, "commit": COMMIT,
                        "sha256": FILES, "n_systems": len(grid.systems), "n_documents": len(grid.docs),
                        "systems": grid.systems},
            "metric_means": {k: float(v.mean()) for k, v in base.items()},
            "summary_kendall_with_length": length_tracking,
            "summary_kendall_with_source_bigram_overlap": extractive_tracking,
            "dimensions": results,
            "n_boot": args.n_boot, "n_perm": args.n_perm, "seed": args.seed, "seconds": round(elapsed, 1),
            "python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(),
            "processor": platform.processor(),
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n")
        log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
