"""Add a metric of your own, run it next to the built-ins, and write an HTML report.

    python examples/custom_metric_and_report.py [OUTPUT_DIR]

Offline: the model is the simulated arithmetic model, the data are the
200 synthetic questions the CI gate uses.
"""

from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

from llmeval import load_config, run_from_config, save_run
from llmeval.metrics import FunctionMetric, Metric, MetricInput, register_metric
from llmeval.report import build_report, render_html

ROOT = Path(__file__).parent.parent
_NUMBER = re.compile(r"-?\d+")


class AbsoluteErrorScore(Metric):
    """1 / (1 + |answer - reference|): full credit when right, partial credit for near misses.

    A class is the general form: `requires` tells the runner to check every sample has a
    reference before any model call, and `score_batch_with_details` (inherited) can be
    overridden to keep an explanation next to each score.
    """

    name = "abs_error_score"

    def score(self, item: MetricInput) -> float:
        got = _NUMBER.search(item.prediction)
        if got is None:
            return 0.0
        return max(1.0 / (1.0 + abs(int(got.group()) - int(ref))) for ref in item.references)


# Registered metrics can be named in YAML configs and on the command line, like the built-ins.
register_metric("abs_error_score", AbsoluteErrorScore, overwrite=True)
# A plain function is enough for simple cases.
# This one needs no reference: it only checks the answer is a bare integer.
register_metric("is_integer",
                lambda: FunctionMetric("is_integer", lambda pred, refs: float(bool(_NUMBER.fullmatch(pred.strip()))),
                                       requires=()),
                overwrite=True)


def main(out: Path) -> None:
    config = load_config(ROOT / "configs" / "arithmetic_sim.yaml", [
        "name=arithmetic-custom-metric",
        "metrics=[exact_match, abs_error_score, is_integer]",
    ])
    record = run_from_config(config, command=["python", "examples/custom_metric_and_report.py"])
    run_dir = save_run(record, out)
    for name, value in record.result.aggregates.items():
        print(f"{name:<18} {value:.3f}")
    report = run_dir / "report.html"
    report.write_text(render_html(build_report(record)), encoding="utf-8")
    print(f"report: {report}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="llmeval-")))
