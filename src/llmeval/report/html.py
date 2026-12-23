"""Render a Report as one self-contained HTML file.

No template engine and no external assets: CSS and a small script are inlined
and charts are inline SVG, so the file can be attached to a CI run, emailed or
opened offline years later and still look the same.

Model outputs, judge rationales and dataset text are untrusted. Everything
goes through `html.escape`, and a Content-Security-Policy allows no network
access and only the one inline script, pinned by its sha256 hash, so even a
missed escape could not run injected code.
"""

from __future__ import annotations

import base64
import hashlib
import json
from html import escape
from typing import Any

from ..stats import Interval
from .build import RankedSamples, Report, SampleView, SliceGroup

# Long texts are cut in tables and shown in full inside the sample cards.
_PREVIEW_CHARS = 160

_CSS = """
:root { --fg:#1d1d1f; --muted:#6e6e73; --line:#d9d9de; --bg:#fff; --soft:#f5f5f7;
        --accent:#2f5fb3; --bad:#b3261e; --good:#1e7b34; }
@media (prefers-color-scheme: dark) {
  :root { --fg:#e8e8ed; --muted:#a1a1a6; --line:#3a3a3c; --bg:#1c1c1e; --soft:#2c2c2e;
          --accent:#7fa7f0; --bad:#ff8a80; --good:#7bd88f; } }
* { box-sizing: border-box; }
body { font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; color: var(--fg); background: var(--bg);
       margin: 0 auto; max-width: 1180px; padding: 24px; }
h1 { font-size: 22px; margin: 0 0 4px; } h2 { font-size: 17px; margin: 32px 0 8px; border-bottom: 1px solid var(--line);
     padding-bottom: 4px; } h3 { font-size: 14px; margin: 18px 0 6px; }
.meta { color: var(--muted); } .meta code { color: var(--fg); }
table { border-collapse: collapse; width: 100%; margin: 6px 0 12px; }
th, td { text-align: left; padding: 4px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }
th { font-weight: 600; background: var(--soft); position: sticky; top: 0; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.sig { color: var(--bad); font-weight: 600; } .up { color: var(--good); } .down { color: var(--bad); }
.notes { background: var(--soft); border-left: 3px solid var(--accent); padding: 8px 12px; margin: 12px 0; }
.notes li { margin: 2px 0; }
.card { border: 1px solid var(--line); border-radius: 6px; padding: 6px 12px; margin: 4px 0; }
.card[open] { padding-bottom: 10px; }
.card pre, td pre { white-space: pre-wrap; word-break: break-word; margin: 2px 0 6px; background: var(--soft);
                    padding: 6px 8px; border-radius: 4px; font-size: 13px; }
.label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
.err { color: var(--bad); }
svg.ci { vertical-align: middle; } svg.ci line.axis { stroke: var(--line); } svg.ci line.zero { stroke: var(--muted); }
svg.ci line.bar { stroke: var(--accent); stroke-width: 2; } svg.ci circle { fill: var(--accent); }
input#filter { width: 320px; padding: 4px 8px; margin: 4px 0 8px; }
details > summary { cursor: pointer; }
.small { font-size: 12px; color: var(--muted); }
"""

# Filters the sample table by text. The page works without it.
_SCRIPT = """
document.getElementById('filter').addEventListener('input', function (e) {
  var q = e.target.value.toLowerCase();
  document.querySelectorAll('#samples tbody tr').forEach(function (row) {
    row.hidden = q !== '' && row.textContent.toLowerCase().indexOf(q) === -1;
  });
});
"""


def _csp() -> str:
    digest = base64.b64encode(hashlib.sha256(_SCRIPT.encode("utf-8")).digest()).decode("ascii")
    return f"default-src 'none'; style-src 'unsafe-inline'; script-src 'sha256-{digest}'; img-src data:"


def render_html(report: Report) -> str:
    """The report as an HTML document (a str; write it with encoding='utf-8')."""
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        f'<meta http-equiv="Content-Security-Policy" content="{_csp()}">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{escape(report.title)}</title><style>{_CSS}</style></head><body>",
        _header(report),
        _notes(report.notes + (report.comparison.warnings if report.comparison else [])),
        _aggregates(report),
    ]
    if report.comparison is not None:
        parts.append(_comparison(report))
    if report.stats is not None:
        parts.append(_stats(report))
    if report.slices:
        parts.append("<h2>Slices</h2>")
        parts.append(f'<p class="small">Each slice is compared with all other samples of the run (two-sided '
                     f'permutation test). Rows marked <span class="sig">*</span> have a Holm-adjusted p below '
                     f"{1 - report.confidence:.2f}.</p>")
        parts.extend(_slice_table(report, g) for g in report.slices)
    by_id = {s.sample_id: s for s in report.samples}
    if any(r.sample_ids for r in report.worst):
        parts.append("<h2>Lowest-scoring samples</h2>")
        parts.extend(_ranked(report, r, by_id, kind="worst") for r in report.worst)
    if any(r.sample_ids for r in report.regressions):
        parts.append("<h2>Biggest drops against the baseline</h2>")
        parts.extend(_ranked(report, r, by_id, kind="drop") for r in report.regressions)
    parts.append(_sample_table(report))
    parts.append(f'<p class="small">Generated by llmeval {escape(report.llmeval_version)} from run '
                 f"<code>{escape(report.manifest.run_id)}</code>.</p>")
    parts.append(f"<script>{_SCRIPT}</script></body></html>")
    return "\n".join(parts) + "\n"


# ------------------------------------------------------------------ sections


def _header(r: Report) -> str:
    m = r.manifest
    git = "not a git checkout"
    if m.git.commit:
        git = f"<code>{escape(m.git.commit[:10])}</code>" + (" (uncommitted changes)" if m.git.dirty else "")
    rows = [
        ("model", f"<code>{escape(r.model_name)}</code>"),
        ("dataset", f"{escape(r.dataset_name)}, {m.dataset.n_used} of {m.dataset.n_total} samples, sha256 "
                    f"<code>{escape(m.dataset.sha256[:12])}</code>"),
        ("run", f"<code>{escape(m.run_id)}</code>, config <code>{escape(m.config_hash[:12])}</code>, seed {m.seed}"),
        ("code", git),
        ("when", f"{escape(m.started_at.isoformat(timespec='seconds'))}"
                 + (f", {m.duration_s:.2f}s" if m.duration_s is not None else "")),
        ("environment", f"Python {escape(m.python)}, {escape(m.platform)}"),
    ]
    meta = "".join(f"<div><span class='label'>{k}</span> {v}</div>" for k, v in rows)
    return f"<h1>{escape(r.title)}</h1><div class='meta'>{meta}</div>"


def _notes(notes: list[str]) -> str:
    if not notes:
        return ""
    return "<div class='notes'><ul>" + "".join(f"<li>{escape(n)}</li>" for n in notes) + "</ul></div>"


def _aggregates(r: Report) -> str:
    pct = round(r.confidence * 100)
    rows = []
    for m in r.metrics:
        ci = m.ci
        rows.append(
            f"<tr><td>{escape(m.name)}</td><td class='num'>{m.mean:.4f}</td>"
            f"<td class='num'>{_fmt_ci(ci)}</td><td>{_ci_svg(ci, m.mean, 0.0, 1.0)}</td>"
            f"<td class='small'>{escape(ci.method) if ci else ''}</td></tr>")
    errors = f", {r.n_errors} failed" if r.n_errors else ""
    return (f"<h2>Scores</h2><p class='small'>n = {r.n_samples}{errors}. {pct}% CIs: Wilson for 0/1 metrics, "
            "BCa bootstrap otherwise.</p><table><thead><tr><th>metric</th><th class='num'>mean</th>"
            f"<th class='num'>{pct}% CI</th><th></th><th>method</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>")


def _comparison(r: Report) -> str:
    c = r.comparison
    assert c is not None
    pct = round(c.confidence * 100)
    widest = max([abs(x) for d in c.metrics if d.ci for x in (d.ci.low, d.ci.high)] + [0.05])
    rows = []
    for d in c.metrics:
        cls = "up" if d.delta > 0 else "down" if d.delta < 0 else ""
        star = " <span class='sig'>*</span>" if d.significant else ""
        rows.append(
            f"<tr><td>{escape(d.metric)}</td><td class='num'>{d.mean_a:.4f}</td><td class='num'>{d.mean_b:.4f}</td>"
            f"<td class='num {cls}'>{d.delta:+.4f}{star}</td><td class='num'>{_fmt_ci(d.ci, signed=True)}</td>"
            f"<td>{_ci_svg(d.ci, d.delta, -widest, widest, zero=True)}</td>"
            f"<td class='num'>{d.wins}/{d.losses}/{d.ties}</td><td class='num'>{_fmt_p(d.p_value)}</td>"
            f"<td class='num'>{_fmt_p(d.p_value_holm)}</td></tr>")
    return (f"<h2>Against the baseline</h2><p class='small'>Baseline <code>{escape(c.run_a)}</code> "
            f"({escape(c.model_a)}), {c.n_paired} paired samples. Delta is this run minus the baseline; "
            f"<span class='sig'>*</span> marks a Holm-adjusted p below {1 - c.confidence:.2f} "
            "(paired sign-flip test).</p>"
            "<table><thead><tr><th>metric</th><th class='num'>baseline</th><th class='num'>this run</th>"
            f"<th class='num'>delta</th><th class='num'>{pct}% CI</th><th></th><th class='num'>win/loss/tie</th>"
            f"<th class='num'>p</th><th class='num'>p (Holm)</th></tr></thead><tbody>{''.join(rows)}</tbody></table>")


def _stats(r: Report) -> str:
    s = r.stats
    assert s is not None
    items = [f"{s.n_model_calls} model calls", f"concurrency {s.concurrency}", f"{s.n_retries} retries",
             f"tokens {s.input_tokens} in / {s.output_tokens} out"]
    if s.service is not None:
        items.append(f"latency p50 {s.service.p50 * 1000:.1f} ms, p95 {s.service.p95 * 1000:.1f} ms")
    if s.cost_usd is not None:
        items.append(f"cost ${s.cost_usd:.4f}")
    return "<h2>Run</h2><p>" + escape(" · ".join(items)) + "</p>"


def _slice_table(r: Report, g: SliceGroup) -> str:
    names = [m.name for m in r.metrics]
    head = "".join(f"<th class='num'>{escape(n)}</th><th class='num'>vs rest</th>" for n in names)
    rows = []
    for lv in g.levels:
        cells = []
        for sm in lv.metrics:
            star = ""
            if sm.p_value_holm is not None and sm.p_value_holm < 1 - r.confidence:
                star = " <span class='sig'>*</span>"
            title = "" if sm.p_value is None else (f" title='p = {_fmt_p(sm.p_value)}, "
                                                    f"Holm {_fmt_p(sm.p_value_holm)}'")
            diff = "" if sm.diff_vs_rest is None else f"{sm.diff_vs_rest:+.3f}{star}"
            cells.append(f"<td class='num'>{sm.mean:.3f} <span class='small'>{_fmt_ci(sm.ci, digits=2)}</span></td>"
                         f"<td class='num'{title}>{diff}</td>")
        err = f" <span class='err small'>({lv.n_errors} failed)</span>" if lv.n_errors else ""
        rows.append(f"<tr><td>{escape(lv.level)}{err}</td><td class='num'>{lv.n}</td>{''.join(cells)}</tr>")
    return (f"<h3>by {escape(g.key)}</h3><table><thead><tr><th>{escape(g.key)}</th><th class='num'>n</th>{head}"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table>")


def _ranked(r: Report, ranked: RankedSamples, by_id: dict[str, SampleView], *, kind: str) -> str:
    if not ranked.sample_ids:
        return ""
    what = "score" if kind == "worst" else "change"
    tie = ""
    if ranked.n_tied > 1 and ranked.n_tied > sum(v == ranked.values[-1] for v in ranked.values):
        tie = (f" <span class='small'>({ranked.n_tied} samples share the {what} {ranked.values[-1]:.3f}; "
               "the first ones in run order are shown)</span>")
    cards = "".join(_sample_card(by_id[sid], focus=ranked.metric, value=v, kind=kind)
                    for sid, v in zip(ranked.sample_ids, ranked.values, strict=True))
    return f"<h3>{escape(ranked.metric)}{tie}</h3>{cards}"



def _sample_card(s: SampleView, *, focus: str, value: float, kind: str) -> str:
    badge = f"{focus} = {value:.3f}" if kind == "worst" else f"{focus} {value:+.3f} vs baseline"
    scores = ", ".join(f"{escape(k)} {v:.3f}" for k, v in s.scores.items())
    parts = [f"<details class='card'><summary><b>{escape(s.sample_id)}</b> · {escape(badge)} "
             f"<span class='small'>({scores})</span>"
             + (" <span class='err small'>failed</span>" if s.error else "") + "</summary>"]
    if s.metadata:
        parts.append(f"<div class='small'>{escape(_short_json(s.metadata))}</div>")
    parts.append(f"<div class='label'>input</div><pre>{escape(s.input)}</pre>")
    if s.error:
        parts.append(f"<div class='label err'>error</div><pre>{escape(s.error)}</pre>")
    parts.append(f"<div class='label'>output</div><pre>{escape(s.output)}</pre>")
    if kind == "drop" and s.baseline_output is not None:
        parts.append(f"<div class='label'>baseline output</div><pre>{escape(s.baseline_output)}</pre>")
    if s.references:
        refs = "\n".join(f"- {ref}" for ref in s.references)
        parts.append(f"<div class='label'>references</div><pre>{escape(refs)}</pre>")
    if focus in s.details:
        parts.append(_details(focus, s.details[focus]))
    parts.append(f"<div class='small'><a href='#s-{_anchor(s.sample_id)}'>row in the sample table</a></div></details>")
    return "".join(parts)


def _details(metric: str, details: dict[str, Any]) -> str:
    """What a metric explained about its score: a judge's reasoning, faithfulness claims, anything else as JSON."""
    out = [f"<div class='label'>{escape(metric)}: details</div>"]
    rest = dict(details)
    reasoning = rest.pop("reasoning", None)
    if reasoning:
        out.append(f"<pre>{escape(str(reasoning))}</pre>")
    claims = rest.pop("claims", None)
    if isinstance(claims, list) and claims:
        rows = []
        for c in claims:
            if not isinstance(c, dict):
                continue
            label = str(c.get("label", ""))
            cls = "up" if label == "supported" else "down" if label in ("contradicted", "not_found") else ""
            found = c.get("evidence_found")
            mark = "" if found is None else (" ✓" if found else " (quote not found)")
            rows.append(f"<tr><td>{escape(str(c.get('claim', '')))}</td><td class='{cls}'>{escape(label)}</td>"
                        f"<td>{escape(str(c.get('evidence', '')))}{escape(mark)}</td>"
                        f"<td class='small'>{escape(str(c.get('reasoning', '')))}</td></tr>")
        out.append("<table><thead><tr><th>claim</th><th>verdict</th><th>evidence</th><th>reasoning</th></tr></thead>"
                   f"<tbody>{''.join(rows)}</tbody></table>")
    if rest:
        out.append(f"<pre>{escape(json.dumps(rest, indent=2, sort_keys=True, default=str))}</pre>")
    return "".join(out)


def _sample_table(r: Report) -> str:
    names = [m.name for m in r.metrics]
    base = r.comparison is not None
    head = "".join(f"<th class='num'>{escape(n)}</th>" for n in names)
    rows = []
    for s in r.samples:
        cells = []
        for n in names:
            v = s.scores.get(n)
            cell = "" if v is None else f"{v:.3f}"
            if base and s.baseline_scores is not None and n in s.baseline_scores and v is not None:
                d = v - s.baseline_scores[n]
                if abs(d) > 1e-9:
                    cell += f" <span class='{'up' if d > 0 else 'down'} small'>{d:+.2f}</span>"
            cells.append(f"<td class='num'>{cell}</td>")
        err = " <span class='err small'>failed</span>" if s.error else ""
        rows.append(f"<tr id='s-{_anchor(s.sample_id)}'><td>{escape(s.sample_id)}{err}</td>"
                    f"<td>{escape(_preview(s.input))}</td><td>{escape(_preview(s.output))}</td>"
                    f"<td>{escape(_preview(' | '.join(s.references)))}</td>{''.join(cells)}</tr>")
    return ("<h2>All samples</h2><input id='filter' type='search' placeholder='filter rows by text'>"
            "<table id='samples'><thead><tr><th>id</th><th>input</th><th>output</th><th>references</th>"
            f"{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>")


# ------------------------------------------------------------------ helpers


def _fmt_ci(ci: Interval | None, *, signed: bool = False, digits: int = 4) -> str:
    if ci is None:
        return ""
    f = f"{{:+.{digits}f}}" if signed else f"{{:.{digits}f}}"
    return f"[{f.format(ci.low)}, {f.format(ci.high)}]"


def _fmt_p(p: float | None) -> str:
    if p is None:
        return ""
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def _ci_svg(ci: Interval | None, estimate: float, lo: float, hi: float, *, zero: bool = False) -> str:
    """A small forest-plot row: the CI as a bar and the estimate as a dot, on a fixed axis."""
    width, height, pad = 160, 14, 4
    if ci is not None:
        lo, hi = min(lo, ci.low), max(hi, ci.high)
    lo, hi = min(lo, estimate), max(hi, estimate)
    span = hi - lo or 1.0

    def x(v: float) -> float:
        return round(pad + (v - lo) / span * (width - 2 * pad), 2)

    y = height / 2
    parts = [f"<svg class='ci' width='{width}' height='{height}' role='img' aria-label='estimate {estimate:.3f}'>",
             f"<line class='axis' x1='{pad}' x2='{width - pad}' y1='{y}' y2='{y}'/>"]
    if zero and lo < 0 < hi:
        parts.append(f"<line class='zero' x1='{x(0)}' x2='{x(0)}' y1='1' y2='{height - 1}'/>")
    if ci is not None:
        parts.append(f"<line class='bar' x1='{x(ci.low)}' x2='{x(ci.high)}' y1='{y}' y2='{y}'/>")
    parts.append(f"<circle cx='{x(estimate)}' cy='{y}' r='3'/></svg>")
    return "".join(parts)


def _preview(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PREVIEW_CHARS else text[: _PREVIEW_CHARS - 1] + "…"


def _anchor(sample_id: str) -> str:
    """An id attribute value that is safe for any sample id (ids are user data)."""
    return hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:12]


def _short_json(data: dict[str, Any]) -> str:
    text = json.dumps(data, sort_keys=True, default=str, ensure_ascii=False)
    return text if len(text) <= 300 else text[:299] + "…"
