"""Command line interface.

    llmeval run CONFIG [--set key=value ...] [--output-dir DIR] [--dry-run]
    llmeval score CONFIG --predictions FILE [--missing error|zero] [--set key=value ...] [--output-dir DIR]
    llmeval compare RUN_A RUN_B [--confidence C] [--n-resamples N] [--seed S] [--json]
    llmeval gate BASELINE CANDIDATE --policy POLICY [--json] [--summary-file FILE]
    llmeval power RUN_A [RUN_B] [--sizes 50 200 1000] [--alpha A] [--power P] [--resample TRIALS] [--json]
    llmeval report RUN [--baseline RUN] [--slice-by KEY ...] [--worst K] [-o FILE] [--json]
    llmeval runs [DIR] [--model M] [--name N] [--limit K] [--rebuild] [--json]
    llmeval metrics

Exit codes: 0 success, 1 the run or comparison failed, 2 bad config or arguments,
3 a regression gate failed (so CI can tell "worse" from "broken").
argparse keeps the CLI dependency-free; there are only eight commands.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .compare import compare_runs, format_comparison, format_power, power_analysis
from .config import RunConfigError, load_config
from .datasets import DatasetError
from .experiment import RunRecord, plan_run, run_from_config, score_from_config
from .gate import GatePolicyError, format_gate, format_gate_markdown, gate_runs, load_policy
from .index import INDEX_FILE, RunIndex
from .metrics import MetricError, MetricRequirementError, UnknownMetricError, list_metrics
from .models import ConfigError as ModelConfigError
from .models import ModelError
from .outputs import PredictionsError
from .report import ReportError, build_report, render_html
from .runner import ProgressFn
from .stats import metric_intervals
from .store import RunStoreError, load_run, save_run
from .usage import RunStats

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_GATE_FAILED = 0, 1, 2, 3

# Errors the user can fix by editing the config or the dataset.
_CONFIG_ERRORS = (RunConfigError, GatePolicyError, ReportError, DatasetError, MetricRequirementError,
                  UnknownMetricError, ModelConfigError, PredictionsError)

log = logging.getLogger("llmeval")


def _unit_interval(text: str) -> float:
    value = float(text)
    if not 0.0 < value < 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {text}")
    return value


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 2:
        raise argparse.ArgumentTypeError(f"must be at least 2, got {text}")
    return value


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llmeval", description="Evaluate LLM outputs against a dataset.")
    p.add_argument("--version", action="version", version=f"llmeval {__version__}")
    p.add_argument("-v", "--verbose", action="count", default=0, help="-v for info logs, -vv for debug")
    sub = p.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run an evaluation from a YAML config")
    run.add_argument("config", type=Path)
    run.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                     help="override a config value, e.g. --set params.temperature=0.7 (repeatable)")
    run.add_argument("--output-dir", type=Path, help="where to write the run (default: config output_dir)")
    run.add_argument("--dry-run", action="store_true",
                     help="validate the config, data and metrics and show the first prompt; no model calls")

    sc = sub.add_parser("score", help="score outputs made outside llmeval (an agent, a Colab run) from a JSONL file")
    sc.add_argument("config", type=Path, help="run config: dataset, metrics, and model.spec naming the system")
    sc.add_argument("--predictions", type=Path, required=True,
                    help="JSONL with one {\"id\": ..., \"output\": ...} per sample")
    sc.add_argument("--missing", choices=("error", "zero"), default="error",
                    help="samples without a prediction: fail (default) or score them 0 as failures")
    sc.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                    help="override a config value, e.g. --set dataset.limit=50")
    sc.add_argument("--output-dir", type=Path, help="where to write the run (default: config output_dir)")

    cmp = sub.add_parser("compare", help="compare run B against baseline run A")
    cmp.add_argument("run_a", type=Path)
    cmp.add_argument("run_b", type=Path)
    cmp.add_argument("--confidence", type=_unit_interval, default=0.95, help="CI level (default 0.95)")
    cmp.add_argument("--n-resamples", type=_positive_int, default=2000, help="bootstrap draws (default 2000)")
    cmp.add_argument("--seed", type=int, default=0, help="seed for bootstrap and permutation draws")
    cmp.add_argument("--json", action="store_true", help="print the comparison as JSON")

    gt = sub.add_parser("gate", help="pass or fail a candidate run against a baseline run (for CI)")
    gt.add_argument("baseline", type=Path)
    gt.add_argument("candidate", type=Path)
    gt.add_argument("--policy", type=Path, required=True, help="gate policy YAML (see gates/)")
    gt.add_argument("--json", action="store_true", help="print the gate result as JSON")
    gt.add_argument("--summary-file", type=Path,
                    help="append a markdown summary here, e.g. \"$GITHUB_STEP_SUMMARY\" in GitHub Actions")

    pw = sub.add_parser("power", help="what difference a dataset of a given size can detect, from pilot runs")
    pw.add_argument("run_a", type=Path)
    pw.add_argument("run_b", type=Path, nargs="?", help="second run; without it, only CI widths are shown")
    pw.add_argument("--sizes", type=_positive_int, nargs="+", default=[50, 200, 1000], metavar="N")
    pw.add_argument("--alpha", type=_unit_interval, default=0.05)
    pw.add_argument("--power", type=_unit_interval, default=0.8)
    pw.add_argument("--resample", type=_positive_int, default=0, metavar="TRIALS",
                    help="also estimate the MDE by resampling the pilot differences (two runs only)")
    pw.add_argument("--seed", type=int, default=0)
    pw.add_argument("--json", action="store_true")

    rp = sub.add_parser("report", help="write a static HTML report for a run")
    rp.add_argument("run", type=Path)
    rp.add_argument("--baseline", type=Path, help="a baseline run to compare against")
    rp.add_argument("--slice-by", nargs="+", metavar="KEY",
                    help="metadata keys to break results down by (default: picked automatically)")
    rp.add_argument("--no-slices", action="store_true", help="skip the per-slice breakdown")
    rp.add_argument("--max-levels", type=_positive_int, default=12,
                    help="automatic slicing skips keys with more distinct values than this (default 12)")
    rp.add_argument("--worst", type=int, default=5, metavar="K", help="lowest-scoring samples shown per metric")
    rp.add_argument("--confidence", type=_unit_interval, default=0.95)
    rp.add_argument("--seed", type=int, default=0)
    rp.add_argument("-o", "--output", type=Path, help="output file (default: RUN/report.html)")
    rp.add_argument("--json", action="store_true", help="write the report data as JSON instead of HTML")

    runs = sub.add_parser("runs", help="list saved runs from the run index, newest first")
    runs.add_argument("dir", type=Path, nargs="?", default=Path("runs"), help="runs directory (default: runs)")
    runs.add_argument("--model", help="only runs of this model, e.g. openai:gpt-4o-mini")
    runs.add_argument("--name", help="only runs with this run name")
    runs.add_argument("--limit", type=int, default=20, help="show at most this many (default 20)")
    runs.add_argument("--rebuild", action="store_true", help="re-index every run directory first")
    runs.add_argument("--json", action="store_true", help="print rows as JSON")

    sub.add_parser("metrics", help="list available metrics, including plugins")
    return p


def _cmd_run(args: argparse.Namespace, argv: Sequence[str]) -> int:
    config = load_config(args.config, args.overrides)
    if args.dry_run:
        plan = plan_run(config)
        print(f"config ok: {plan.run_name} (hash {plan.config_hash[:12]})")
        print(f"model:    {plan.model_spec} (not contacted)")
        print(f"dataset:  {plan.dataset_path}, {plan.n_selected} of {plan.n_total} samples")
        print(f"metrics:  {', '.join(plan.metrics)}")
        print("first prompt:\n" + "\n".join(f"  | {line}" for line in plan.first_prompt.splitlines()))
        return EXIT_OK

    progress = _progress_printer() if sys.stderr.isatty() else None
    record = run_from_config(config, command=["llmeval", *argv], progress=progress)
    _print_run(record, save_run(record, args.output_dir))
    return EXIT_OK


def _cmd_score(args: argparse.Namespace, argv: Sequence[str]) -> int:
    config = load_config(args.config, args.overrides)
    record = score_from_config(config, args.predictions, on_missing=args.missing, command=["llmeval", *argv])
    _print_run(record, save_run(record, args.output_dir))
    info = record.manifest.predictions
    if info is not None and info.n_missing:
        print(f"warning: {info.n_missing} sample(s) had no prediction and scored 0", file=sys.stderr)
    return EXIT_OK


def _print_run(record: RunRecord, run_dir: Path) -> None:
    res = record.result
    print(f"run {record.manifest.run_id}: {len(res.samples)} samples, {res.n_errors} errors, "
          f"{res.n_cached} cached, {record.manifest.duration_s:.2f}s")
    width = max(len(k) for k in res.aggregates)
    intervals = metric_intervals(res, seed=record.config.seed)
    if intervals:
        print(f"  {'':<{width}}  {'mean':>6}  95% CI (n={len(res.samples)}; Wilson for 0/1 metrics, else bootstrap)")
    for name, value in res.aggregates.items():
        ci = intervals.get(name)
        print(f"  {name:<{width}}  {value:.4f}" + (f"  [{ci.low:.4f}, {ci.high:.4f}]" if ci else ""))
    if res.stats is not None:
        for line in format_stats(res.stats):
            print(line)
    print(f"saved to {run_dir}")
    if res.n_errors:
        print(f"warning: {res.n_errors} sample(s) failed and scored 0; see samples.jsonl", file=sys.stderr)


def _progress_printer() -> ProgressFn:
    def show(done: int, total: int) -> None:
        print(f"\r{done}/{total} samples", end="\n" if done == total else "", file=sys.stderr, flush=True)
    return show


def format_stats(stats: RunStats) -> list[str]:
    # throughput is 0 for scored outputs whose generation time is unknown, so it is left out there
    rate = f"{stats.throughput_per_s:.1f} samples/s, " if stats.wall_time_s > 0 else ""
    lines = [f"  {stats.n_model_calls} model calls, concurrency {stats.concurrency}, {rate}{stats.n_retries} retries"]
    if stats.service is not None:
        lat = stats.service
        lines.append(f"  latency (model): p50 {lat.p50 * 1000:.1f} ms, p95 {lat.p95 * 1000:.1f} ms, "
                     f"max {lat.max * 1000:.1f} ms over {lat.n} calls")
    if stats.total_wait_s > 0:
        lines.append(f"  waited {stats.total_wait_s:.2f}s in rate limiting and retry backoff")
    lines.append(f"  tokens: {stats.input_tokens} in, {stats.output_tokens} out"
                 + (f" (+{stats.cached_input_tokens} in, {stats.cached_output_tokens} out from cache)"
                    if stats.cached_input_tokens or stats.cached_output_tokens else ""))
    if stats.cost_usd is not None:
        lines.append(f"  cost: ${stats.cost_usd:.4f} (${stats.cost_usd_uncached:.4f} with a cold cache)")
    return lines


def _cmd_compare(args: argparse.Namespace) -> int:
    comparison = compare_runs(load_run(args.run_a), load_run(args.run_b), confidence=args.confidence,
                              n_resamples=args.n_resamples, seed=args.seed)
    print(comparison.model_dump_json(indent=2) if args.json else format_comparison(comparison))
    return EXIT_OK


def _cmd_gate(args: argparse.Namespace) -> int:
    policy = load_policy(args.policy)  # before loading runs, so a typo in the policy fails fast
    result = gate_runs(load_run(args.baseline), load_run(args.candidate), policy)
    print(result.model_dump_json(indent=2) if args.json else format_gate(result))
    if args.summary_file is not None:
        with open(args.summary_file, "a", encoding="utf-8") as f:
            f.write(format_gate_markdown(result))
    return EXIT_OK if result.passed else EXIT_GATE_FAILED


def _cmd_power(args: argparse.Namespace) -> int:
    run_b = load_run(args.run_b) if args.run_b else None
    try:
        analysis = power_analysis(load_run(args.run_a), run_b, args.sizes, alpha=args.alpha, power=args.power,
                                  resample_trials=args.resample, seed=args.seed)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_USAGE
    print(analysis.model_dump_json(indent=2) if args.json else format_power(analysis))
    return EXIT_OK


def _cmd_report(args: argparse.Namespace) -> int:
    if args.no_slices and args.slice_by:
        print("error: --slice-by and --no-slices are mutually exclusive", file=sys.stderr)
        return EXIT_USAGE
    record = load_run(args.run)
    baseline = load_run(args.baseline) if args.baseline else None
    report = build_report(record, baseline=baseline, slice_by=[] if args.no_slices else args.slice_by,
                          max_levels=args.max_levels, worst_k=args.worst, confidence=args.confidence,
                          seed=args.seed)
    out = args.output or args.run / ("report.json" if args.json else "report.html")
    text = report.model_dump_json(indent=2) if args.json else render_html(report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    sliced = ", ".join(g.key for g in report.slices) or "none"
    print(f"wrote {out} ({report.n_samples} samples, slices: {sliced})")
    return EXIT_OK


def _cmd_runs(args: argparse.Namespace) -> int:
    if not args.dir.is_dir():
        print(f"error: no runs directory at {args.dir}", file=sys.stderr)
        return EXIT_USAGE
    if args.limit < 1:
        print("error: --limit must be positive", file=sys.stderr)
        return EXIT_USAGE
    with RunIndex(args.dir / INDEX_FILE) as index:
        if args.rebuild:
            n, skipped = index.rebuild(args.dir)
            print(f"indexed {n} runs" + (f", skipped {len(skipped)}" if skipped else ""), file=sys.stderr)
            for reason in skipped:
                print(f"  skipped {reason}", file=sys.stderr)
        rows = index.query(model_name=args.model, run_name=args.name, limit=args.limit)
    if args.json:
        print(json.dumps([r.model_dump(mode="json") for r in rows], indent=2))
        return EXIT_OK
    if not rows:
        print("no runs found" + ("" if args.rebuild else " (try --rebuild if runs were copied in)"))
        return EXIT_OK
    for r in rows:
        scores = ", ".join(f"{k}={v:.3f}" for k, v in r.aggregates.items())
        p95 = f", p95 {r.latency_p95_s * 1000:.0f} ms" if r.latency_p95_s is not None else ""
        cost = f", ${r.cost_usd:.4f}" if r.cost_usd is not None else ""
        print(f"{r.run_id}  {r.model_name}  n={r.n_samples}{p95}{cost}  {scores}")
    return EXIT_OK


def _dispatch(args: argparse.Namespace, argv: Sequence[str]) -> int:
    if args.command == "run":
        return _cmd_run(args, argv)
    if args.command == "score":
        return _cmd_score(args, argv)
    if args.command == "compare":
        return _cmd_compare(args)
    if args.command == "runs":
        return _cmd_runs(args)
    if args.command == "gate":
        return _cmd_gate(args)
    if args.command == "power":
        return _cmd_power(args)
    if args.command == "report":
        return _cmd_report(args)
    print("\n".join(list_metrics()))
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _build_parser().parse_args(argv)
    level = {0: logging.WARNING, 1: logging.INFO}.get(args.verbose, logging.DEBUG)
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
    code: int | None = None
    try:
        code = _dispatch(args, argv)
        sys.stdout.flush()  # so a closed pipe shows up here, not in the interpreter's exit flush
        return code
    except _CONFIG_ERRORS as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_USAGE
    except (RunStoreError, ModelError, MetricError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_FAILED
    except BrokenPipeError:
        # The reader went away (`llmeval ... | head -1`). Point stdout at devnull so nothing else
        # tries to write to the closed pipe. If the command had finished, its exit code stands (a
        # failed gate still exits 3); if the pipe closed mid-command, report a failure rather than
        # claim a result nobody saw.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        return code if code is not None else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
