"""Command line interface.

    llmeval run CONFIG [--set key=value ...] [--output-dir DIR] [--dry-run]
    llmeval compare RUN_A RUN_B [--json]
    llmeval metrics

Exit codes: 0 success, 1 the run or comparison failed, 2 bad config or arguments.
argparse keeps the CLI dependency-free; there are only three commands.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .compare import compare_runs, format_comparison
from .config import RunConfigError, load_config
from .datasets import DatasetError
from .experiment import plan_run, run_from_config
from .metrics import MetricError, MetricRequirementError, UnknownMetricError, list_metrics
from .models import ConfigError as ModelConfigError
from .models import ModelError
from .store import RunStoreError, load_run, save_run

EXIT_OK, EXIT_FAILED, EXIT_USAGE = 0, 1, 2

# Errors the user can fix by editing the config or the dataset.
_CONFIG_ERRORS = (RunConfigError, DatasetError, MetricRequirementError, UnknownMetricError, ModelConfigError)

log = logging.getLogger("llmeval")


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

    cmp = sub.add_parser("compare", help="compare run B against baseline run A")
    cmp.add_argument("run_a", type=Path)
    cmp.add_argument("run_b", type=Path)
    cmp.add_argument("--json", action="store_true", help="print the comparison as JSON")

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

    record = run_from_config(config, command=["llmeval", *argv])
    run_dir = save_run(record, args.output_dir)
    res = record.result
    print(f"run {record.manifest.run_id}: {len(res.samples)} samples, {res.n_errors} errors, "
          f"{res.n_cached} cached, {record.manifest.duration_s:.2f}s")
    width = max(len(k) for k in res.aggregates)
    for name, value in res.aggregates.items():
        print(f"  {name:<{width}}  {value:.4f}")
    print(f"saved to {run_dir}")
    if res.n_errors:
        print(f"warning: {res.n_errors} sample(s) failed and scored 0; see samples.jsonl", file=sys.stderr)
    return EXIT_OK


def _cmd_compare(args: argparse.Namespace) -> int:
    comparison = compare_runs(load_run(args.run_a), load_run(args.run_b))
    print(comparison.model_dump_json(indent=2) if args.json else format_comparison(comparison))
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _build_parser().parse_args(argv)
    level = {0: logging.WARNING, 1: logging.INFO}.get(args.verbose, logging.DEBUG)
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
    try:
        if args.command == "run":
            return _cmd_run(args, argv)
        if args.command == "compare":
            return _cmd_compare(args)
        print("\n".join(list_metrics()))
        return EXIT_OK
    except _CONFIG_ERRORS as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_USAGE
    except (RunStoreError, ModelError, MetricError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
