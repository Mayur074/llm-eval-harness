"""How well does the offline faithfulness check find human-labelled hallucinations?

Runs `FaithfulnessMetric(extractor="sentence", verifier="lexical")`, the
no-model configuration, on the QA part of RAGTruth (Niu et al., ACL 2024,
https://github.com/ParticleMedia/RAGTruth, MIT licence). RAGTruth has 5,934
QA responses from six LLMs, each annotated by people with the character
spans that are unsupported by or conflict with the retrieved passages.

Two views:
- sentence level: a sentence is a positive if any human span overlaps it;
  the verifier "flags" it if it isn't supported. Precision, recall, F1.
- response level: a response is a positive if it has any human span; the
  score is 1 - faithfulness. AUROC, which needs no threshold on the score.

The verifier's coverage threshold is chosen on the train split (best
sentence-level F1) and reported on the test split, so the test numbers are
not tuned on test data. CIs are percentile bootstraps over responses.

    python scripts/ragtruth_lexical_baseline.py --download
    python scripts/ragtruth_lexical_baseline.py --out experiments/ragtruth_lexical_baseline/results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from llmeval.rag import LexicalClaimVerifier, SentenceClaimExtractor
from llmeval.stats import bootstrap_stat

log = logging.getLogger("ragtruth")

BASE_URL = "https://raw.githubusercontent.com/ParticleMedia/RAGTruth/main/dataset/"
# Pinned so a changed upstream file is noticed instead of silently changing the results.
FILES = {
    "response.jsonl": "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
    "source_info.jsonl": "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b",
}
REFUSAL = "unable to answer based on given passages"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = data_dir / name
        if not target.exists():
            log.info("downloading %s", name)
            urllib.request.urlretrieve(BASE_URL + name, target)


def verify_files(data_dir: Path) -> None:
    for name, digest in FILES.items():
        path = data_dir / name
        if not path.exists():
            raise SystemExit(f"{path} is missing; run with --download first")
        if sha256(path) != digest:
            raise SystemExit(f"{path} does not match the pinned sha256; upstream data changed")


@dataclass
class Response:
    id: str
    model: str
    question: str
    passages: list[str]
    text: str
    spans: list[tuple[int, int]]

    @property
    def hallucinated(self) -> bool:
        return bool(self.spans)


def load_qa(data_dir: Path, split: str) -> list[Response]:
    sources = {}
    with open(data_dir / "source_info.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["task_type"] == "QA":
                info = row["source_info"]
                passages = [p.split(":", 1)[1].strip() if p.startswith("passage") else p.strip()
                            for p in info["passages"].split("\n\n") if p.strip()]
                sources[row["source_id"]] = (info["question"], passages)
    out = []
    with open(data_dir / "response.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["split"] != split or row["source_id"] not in sources:
                continue
            question, passages = sources[row["source_id"]]
            spans = [(lab["start"], lab["end"]) for lab in row["labels"]]
            out.append(Response(row["id"], row["model"], question, passages, row["response"], spans))
    return out


@dataclass
class Scored:
    response: Response
    flagged: list[bool]      # per sentence: verifier did not support it
    human: list[bool]        # per sentence: overlaps a human span
    refusal: list[bool]      # per sentence: the prompt's own refusal sentence
    unmatched: int           # sentences we couldn't locate in the response text

    @property
    def faithfulness(self) -> float:
        return 1.0 - sum(self.flagged) / len(self.flagged) if self.flagged else 1.0


def score_response(r: Response, verifier: LexicalClaimVerifier) -> Scored:
    sentences, _ = SentenceClaimExtractor().extract(r.question, r.text)
    verdicts, _ = verifier.verify(sentences, r.passages)
    flagged, human, refusal, cursor, unmatched = [], [], [], 0, 0
    for sentence, verdict in zip(sentences, verdicts, strict=True):
        start = r.text.find(sentence, cursor)
        if start < 0:
            unmatched += 1
            continue
        end = start + len(sentence)
        cursor = end
        flagged.append(verdict.label != "supported")
        human.append(any(s < end and e > start for s, e in r.spans))
        refusal.append(REFUSAL in sentence.lower())
    return Scored(r, flagged, human, refusal, unmatched)


def prf(pred: np.ndarray, gold: np.ndarray) -> dict[str, float]:
    tp = int(np.sum(pred & gold))
    fp = int(np.sum(pred & ~gold))
    fn = int(np.sum(~pred & gold))
    p = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
    return {"precision": p, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties (a score tie counts as half)."""
    pos, neg = int(labels.sum()), int((~labels).sum())
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[labels].sum() - pos * (pos + 1) / 2) / (pos * neg))


def sentence_arrays(scored: list[Scored]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    flagged = np.array([f for s in scored for f in s.flagged], dtype=bool)
    human = np.array([h for s in scored for h in s.human], dtype=bool)
    refusal = np.array([x for s in scored for x in s.refusal], dtype=bool)
    return flagged, human, refusal


def bootstrap(scored: list[Scored], n_boot: int, seed: int) -> dict[str, list[float]]:
    """95% percentile CIs, resampling whole responses (sentences in a response are not independent).

    Every statistic is computed on the same resampled index sets (same seed), so the CIs are
    those of one shared bootstrap, as in the day 7 version of this script.
    """
    resp_scores = np.array([1 - s.faithfulness for s in scored])
    resp_labels = np.array([s.response.hallucinated for s in scored])
    per_resp = [(np.array(s.flagged, bool), np.array(s.human, bool)) for s in scored]
    lengths = np.array([len(s.response.text) for s in scored], dtype=float)

    def sentence_metric(key: str) -> Callable[[np.ndarray], float]:
        def stat(idx: np.ndarray) -> float:
            pred = np.concatenate([per_resp[i][0] for i in idx])
            gold = np.concatenate([per_resp[i][1] for i in idx])
            return prf(pred, gold)[key]
        return stat

    stats: dict[str, Callable[[np.ndarray], float]] = {
        "auroc": lambda idx: auroc(resp_scores[idx], resp_labels[idx]),
        "length_only_auroc": lambda idx: auroc(lengths[idx], resp_labels[idx]),
        "sentence_f1": sentence_metric("f1"),
        "sentence_precision": sentence_metric("precision"),
        "sentence_recall": sentence_metric("recall"),
    }
    out = {}
    for name, fn in stats.items():
        ci = bootstrap_stat(fn, len(scored), n_resamples=n_boot, method="percentile", seed=seed)
        out[name] = [ci.low, ci.high]
    return out


def evaluate(responses: list[Response], threshold: float) -> list[Scored]:
    verifier = LexicalClaimVerifier(threshold=threshold)
    return [score_response(r, verifier) for r in responses]


def summary(scored: list[Scored]) -> dict[str, object]:
    flagged, human, refusal = sentence_arrays(scored)
    resp_scores = np.array([1 - s.faithfulness for s in scored])
    resp_labels = np.array([s.response.hallucinated for s in scored])
    by_model = {}
    for model in sorted({s.response.model for s in scored}):
        sub = [s for s in scored if s.response.model == model]
        labels = np.array([s.response.hallucinated for s in sub])
        by_model[model] = {
            "n": len(sub), "hallucination_rate": float(labels.mean()),
            "mean_faithfulness": float(np.mean([s.faithfulness for s in sub])),
            "mean_sentences": float(np.mean([len(s.flagged) for s in sub])),
            # Does the score separate good from bad answers *within* one model? (NaN if a class is empty.)
            "within_model_auroc": auroc(np.array([1 - s.faithfulness for s in sub]), labels),
        }
    return {
        "n_responses": len(scored),
        "n_hallucinated_responses": int(resp_labels.sum()),
        "n_sentences": len(flagged),
        "n_hallucinated_sentences": int(human.sum()),
        "n_unmatched_sentences": sum(s.unmatched for s in scored),
        "sentence": prf(flagged, human),
        "sentence_flagged_refusals": int(np.sum(flagged & refusal)),
        "sentence_excluding_refusals": prf(flagged[~refusal], human[~refusal]),
        "response_auroc": auroc(resp_scores, resp_labels),
        # A trivial baseline: longer answers are more often hallucinated. The metric has to beat this to be useful.
        "length_only_auroc": auroc(np.array([len(s.response.text) for s in scored], dtype=float), resp_labels),
        "by_model": by_model,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data/external/ragtruth"))
    ap.add_argument("--download", action="store_true", help="fetch the two RAGTruth files if missing")
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, help="write the results as JSON here")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.download:
        download(args.data_dir)
    verify_files(args.data_dir)
    t0 = time.perf_counter()
    train, test = load_qa(args.data_dir, "train"), load_qa(args.data_dir, "test")
    log.info("loaded %d train and %d test QA responses", len(train), len(test))

    sweep = {}
    for t in args.thresholds:
        m = summary(evaluate(train, t))
        sweep[t] = {"sentence_f1": m["sentence"]["f1"], "response_auroc": m["response_auroc"]}  # type: ignore[index]
        log.info("train  threshold %.2f  sentence F1 %.3f  response AUROC %.3f", t, sweep[t]["sentence_f1"],
                 sweep[t]["response_auroc"])
    best = max(sweep, key=lambda t: sweep[t]["sentence_f1"])

    scored = evaluate(test, best)
    result = summary(scored)
    result["ci95"] = bootstrap(scored, args.n_boot, args.seed)
    s = result["sentence"]
    ci = {k: f"[{lo:.3f}, {hi:.3f}]" for k, (lo, hi) in result["ci95"].items()}
    log.info("test   threshold %.2f (chosen on train)", best)
    log.info("  sentences: %d, %d human-labelled hallucinated",
             result["n_sentences"], result["n_hallucinated_sentences"])
    log.info("  sentence precision %.3f %s  recall %.3f %s  F1 %.3f %s", s["precision"], ci["sentence_precision"],
             s["recall"], ci["sentence_recall"], s["f1"], ci["sentence_f1"])
    log.info("  response AUROC %.3f %s (answer length alone: %.3f %s)", result["response_auroc"], ci["auroc"],
             result["length_only_auroc"], ci["length_only_auroc"])
    elapsed = time.perf_counter() - t0
    log.info("done in %.1fs", elapsed)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dataset": {"name": "RAGTruth QA", "url": BASE_URL, "sha256": FILES},
            "metric": "faithfulness(extractor=sentence, verifier=lexical)",
            "threshold_sweep_train": sweep, "chosen_threshold": best, "test": result,
            "n_boot": args.n_boot, "seed": args.seed, "seconds": round(elapsed, 1),
            "python": platform.python_version(), "machine": platform.machine(),
        }
        args.out.write_text(json.dumps(payload, indent=2) + "\n")
        log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
