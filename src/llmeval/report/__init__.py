"""Static HTML reports for saved runs.

    from llmeval.report import build_report, render_html
    report = build_report(load_run("runs/my-run"), baseline=load_run("runs/baseline"))
    Path("report.html").write_text(render_html(report), encoding="utf-8")
"""

from .build import (
    MetricSummary,
    RankedSamples,
    Report,
    ReportError,
    SampleView,
    SliceGroup,
    SliceLevel,
    SliceMetric,
    auto_slice_keys,
    build_report,
)
from .html import render_html

__all__ = [
    "MetricSummary",
    "RankedSamples",
    "Report",
    "ReportError",
    "SampleView",
    "SliceGroup",
    "SliceLevel",
    "SliceMetric",
    "auto_slice_keys",
    "build_report",
    "render_html",
]
