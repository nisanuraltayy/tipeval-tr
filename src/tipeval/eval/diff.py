"""Run-to-run comparison as a self-contained HTML report (FR-17).

PRD §8 rule: a difference whose 95% bootstrap confidence intervals overlap is
written as "no difference". Judge-based metrics (M3/M4) of a run whose judge
failed validation are withheld and never compared.
"""

from __future__ import annotations

import html
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from tipeval.eval.dataset import CATEGORIES
from tipeval.eval.metrics import MetricValue
from tipeval.eval.report import (
    METRICS,
    MetricDef,
    display_metric,
    format_metric,
    format_number,
    is_presentable,
    judge_state,
    metric_from_dict,
    metric_value,
    withheld_note,
)
from tipeval.eval.runner import load_run

Verdict = Literal["better", "worse", "no difference", "not comparable"]
NO_DIFFERENCE = "no difference (95% CIs overlap)"


@dataclass(frozen=True, slots=True)
class MetricComparison:
    """One metric of run A against run B."""

    metric: MetricDef
    a_text: str
    b_text: str
    delta: float | None
    verdict: Verdict
    reason: str


@dataclass(frozen=True, slots=True)
class QuestionChange:
    """Per-question signal changes from A to B."""

    id: str
    category: str
    improvements: tuple[str, ...]
    regressions: tuple[str, ...]


@dataclass(slots=True)
class RunDiff:
    """Everything the HTML report shows."""

    run_a: Mapping[str, Any]
    run_b: Mapping[str, Any]
    overall: list[MetricComparison]
    by_category: dict[str, list[MetricComparison]]
    improved: list[QuestionChange]
    regressed: list[QuestionChange]
    mixed: list[QuestionChange]
    only_in_a: list[str]
    only_in_b: list[str]
    warnings: list[str] = field(default_factory=list)


def ci_overlap(a: MetricValue, b: MetricValue) -> bool | None:
    """True when the two 95% CIs overlap; None when either has no CI."""
    if a.ci_low is None or a.ci_high is None or b.ci_low is None or b.ci_high is None:
        return None
    return a.ci_low <= b.ci_high and b.ci_low <= a.ci_high


def compare_values(
    metric: MetricDef,
    a: MetricValue | None,
    b: MetricValue | None,
    *,
    a_presentable: bool = True,
    b_presentable: bool = True,
) -> tuple[float | None, Verdict, str]:
    """Return ``(delta B-A, verdict for B, reason)`` under the CI-overlap rule."""
    if not (a_presentable and b_presentable):
        return None, "not comparable", "withheld (judge failed validation)"
    if a is None or b is None:
        return None, "not comparable", "metric unavailable in one run"
    delta = b.value - a.value
    overlap = ci_overlap(a, b)
    if overlap is None:
        if delta == 0:
            return delta, "no difference", "equal point estimates (no CI)"
        direction = _direction(metric, delta)
        return delta, direction, "point estimates only (no CI for this metric)"
    if overlap:
        return delta, "no difference", NO_DIFFERENCE
    return delta, _direction(metric, delta), "95% CIs do not overlap"


def _direction(metric: MetricDef, delta: float) -> Verdict:
    if delta == 0:
        return "no difference"
    better = delta > 0 if metric.higher_is_better else delta < 0
    return "better" if better else "worse"


def _compare_run_metric(
    run_a: Mapping[str, Any], run_b: Mapping[str, Any], metric: MetricDef
) -> MetricComparison:
    delta, verdict, reason = compare_values(
        metric,
        metric_value(run_a, metric.name),
        metric_value(run_b, metric.name),
        a_presentable=is_presentable(run_a, metric),
        b_presentable=is_presentable(run_b, metric),
    )
    return MetricComparison(
        metric,
        display_metric(run_a, metric),
        display_metric(run_b, metric),
        delta,
        verdict,
        reason,
    )


def _compare_category(
    run_a: Mapping[str, Any], run_b: Mapping[str, Any], category: str
) -> list[MetricComparison]:
    cat_a = run_a.get("by_category", {}).get(category, {})
    cat_b = run_b.get("by_category", {}).get(category, {})
    rows = []
    for metric in METRICS:
        if metric.name not in cat_a and metric.name not in cat_b:
            continue
        value_a = metric_from_dict(cat_a.get(metric.name))
        value_b = metric_from_dict(cat_b.get(metric.name))
        a_ok, b_ok = is_presentable(run_a, metric), is_presentable(run_b, metric)
        delta, verdict, reason = compare_values(
            metric, value_a, value_b, a_presentable=a_ok, b_presentable=b_ok
        )
        rows.append(
            MetricComparison(
                metric,
                format_metric(value_a, metric.unit) if a_ok else withheld_note(run_a),
                format_metric(value_b, metric.unit) if b_ok else withheld_note(run_b),
                delta,
                verdict,
                reason,
            )
        )
    return rows


def question_changes(
    record_a: Mapping[str, Any], record_b: Mapping[str, Any], *, judge_comparable: bool
) -> tuple[list[str], list[str]]:
    """Signals that improved and regressed for one question from run A to run B."""
    improvements: list[str] = []
    regressions: list[str] = []

    def track(name: str, before: float | None, after: float | None, higher_better: bool) -> None:
        if before is None or after is None or before == after:
            return
        text = f"{name}: {before:g} → {after:g}"
        (improvements if (after > before) == higher_better else regressions).append(text)

    errored_a, errored_b = bool(record_a.get("error")), bool(record_b.get("error"))
    if errored_a != errored_b:
        (regressions if errored_b else improvements).append(
            "pipeline error" + (" introduced" if errored_b else " fixed")
        )
        return improvements, regressions
    if errored_a:
        return improvements, regressions
    track("hit@5", record_a.get("hit_at_5"), record_b.get("hit_at_5"), True)
    track("reciprocal rank", record_a.get("reciprocal_rank"), record_b.get("reciprocal_rank"), True)
    expected = record_a["expected_refusal"]
    right_a = float(record_a["is_refusal"] == expected)
    right_b = float(record_b["is_refusal"] == expected)
    track("refusal decision correct", right_a, right_b, True)
    if judge_comparable:
        track(
            "correctness",
            record_a.get("correctness_score"),
            record_b.get("correctness_score"),
            True,
        )
        track(
            "unsupported claims",
            record_a.get("unsupported_claims"),
            record_b.get("unsupported_claims"),
            False,
        )
    return improvements, regressions


def diff_runs(run_a: Mapping[str, Any], run_b: Mapping[str, Any]) -> RunDiff:
    """Compare two loaded runs."""
    warnings: list[str] = []
    sha_a = run_a.get("dataset", {}).get("sha256")
    sha_b = run_b.get("dataset", {}).get("sha256")
    if sha_a != sha_b:
        warnings.append(
            "The runs used different dataset files (sha256 differs); "
            "only shared question ids are compared per question."
        )
    if run_a.get("dataset", {}).get("split") != run_b.get("dataset", {}).get("split"):
        warnings.append("The runs used different dataset splits.")
    for label, run in (("A", run_a), ("B", run_b)):
        state = judge_state(run)
        if state == "withheld":
            warnings.append(f"Run {label}: M3/M4 {withheld_note(run)}.")
        elif state == "unvalidated":
            warnings.append(f"Run {label}: judge not yet validated against human labels.")

    overall = [_compare_run_metric(run_a, run_b, m) for m in METRICS]
    by_category = {
        c: _compare_category(run_a, run_b, c)
        for c in CATEGORIES
        if c in run_a.get("by_category", {}) or c in run_b.get("by_category", {})
    }

    judge_comparable = all(judge_state(r) in ("trusted", "unvalidated") for r in (run_a, run_b))
    records_b = {r["id"]: r for r in run_b.get("questions", [])}
    ids_a = [r["id"] for r in run_a.get("questions", [])]
    known_a = set(ids_a)
    improved: list[QuestionChange] = []
    regressed: list[QuestionChange] = []
    mixed: list[QuestionChange] = []
    for record_a in run_a.get("questions", []):
        record_b = records_b.get(record_a["id"])
        if record_b is None:
            continue
        ups, downs = question_changes(record_a, record_b, judge_comparable=judge_comparable)
        change = QuestionChange(record_a["id"], record_a["category"], tuple(ups), tuple(downs))
        if ups and downs:
            mixed.append(change)
        elif ups:
            improved.append(change)
        elif downs:
            regressed.append(change)
    return RunDiff(
        run_a=run_a,
        run_b=run_b,
        overall=overall,
        by_category=by_category,
        improved=improved,
        regressed=regressed,
        mixed=mixed,
        only_in_a=[i for i in ids_a if i not in records_b],
        only_in_b=[i for i in records_b if i not in known_a],
        warnings=warnings,
    )


_CSS = (
    "body{font-family:system-ui,sans-serif;margin:2rem;max-width:80rem;color:#222}"
    "table{border-collapse:collapse;margin-bottom:1.5rem;width:100%}"
    "th,td{border:1px solid #ccc;padding:.35rem .5rem;text-align:left;vertical-align:top}"
    "th{background:#f3f3f3}td.num{font-variant-numeric:tabular-nums;white-space:nowrap}"
    ".better{background:#e3f6e3}.worse{background:#fbe3e3}.same{color:#555}"
    ".na{color:#888}.rule{background:#eef3fb;padding:.5rem}.warn{background:#fff4d6;padding:.5rem}"
)
_VERDICT_TEXT: dict[str, str] = {
    "better": "B better",
    "worse": "B worse",
    "no difference": "no difference",
    "not comparable": "not comparable",
}
_VERDICT_CLASS: dict[str, str] = {
    "better": "better",
    "worse": "worse",
    "no difference": "same",
    "not comparable": "na",
}


def _metric_table(rows: Sequence[MetricComparison]) -> str:
    esc = html.escape
    out = [
        "<table><tr><th>Code</th><th>Metric</th><th>A [95% CI]</th><th>B [95% CI]</th>"
        "<th>Δ (B − A)</th><th>Verdict</th><th>Why</th></tr>"
    ]
    for row in rows:
        delta = "-" if row.delta is None else _signed(row.delta, row.metric)
        out.append(
            f"<tr class='{_VERDICT_CLASS[row.verdict]}'><td>{esc(row.metric.code)}</td>"
            f"<td>{esc(row.metric.label)}</td><td class='num'>{esc(row.a_text)}</td>"
            f"<td class='num'>{esc(row.b_text)}</td><td class='num'>{esc(delta)}</td>"
            f"<td>{_VERDICT_TEXT[row.verdict]}</td><td>{esc(row.reason)}</td></tr>"
        )
    out.append("</table>")
    return "".join(out)


def _signed(delta: float, metric: MetricDef) -> str:
    text = format_number(abs(delta), metric.unit)
    return ("+" if delta >= 0 else "−") + text


def _change_list(title: str, changes: Sequence[QuestionChange]) -> str:
    esc = html.escape
    out = [f"<h3>{esc(title)} ({len(changes)})</h3>"]
    if not changes:
        return out[0] + "<p class='na'>none</p>"
    out.append("<table><tr><th>id</th><th>category</th><th>improved</th><th>regressed</th></tr>")
    for c in changes:
        improved = esc("; ".join(c.improvements))
        regressed = esc("; ".join(c.regressions))
        out.append(
            f"<tr><td>{esc(c.id)}</td><td>{esc(c.category)}</td>"
            f"<td>{improved}</td><td>{regressed}</td></tr>"
        )
    out.append("</table>")
    return "".join(out)


def _run_summary(label: str, run: Mapping[str, Any]) -> str:
    esc = html.escape
    totals = run.get("totals", {})
    dataset = run.get("dataset", {})
    prompts = ", ".join(f"{k}={v}" for k, v in sorted(run.get("prompt_versions", {}).items()))
    cells = [
        label,
        str(run.get("run_id", "")),
        str(run.get("config_id", "")),
        str(run.get("index_version") or "-"),
        prompts,
        f"{dataset.get('split')} ({str(dataset.get('sha256') or '-')[:12]})",
        str(run.get("git_commit") or "-")[:12],
        str(totals.get("questions", 0)),
        f"${float(totals.get('total_cost_usd', 0.0)):.4f}",
    ]
    return "<tr>" + "".join(f"<td>{esc(c)}</td>" for c in cells) + "</tr>"


def render_diff_html(diff: RunDiff) -> str:
    """Render a :class:`RunDiff` as one self-contained HTML page (inline CSS, no scripts)."""
    esc = html.escape
    title = f"{diff.run_a.get('run_id', 'A')} vs {diff.run_b.get('run_id', 'B')}"
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>Run diff — {esc(title)}</title><style>{_CSS}</style></head><body>",
        f"<h1>Run diff</h1><p>{esc(title)}</p>",
        "<table><tr><th></th><th>run</th><th>config_id</th><th>index</th><th>prompts</th>"
        "<th>dataset</th><th>git</th><th>questions</th><th>total cost</th></tr>",
        _run_summary("A", diff.run_a),
        _run_summary("B", diff.run_b),
        "</table>",
        "<p class='rule'>Rule (PRD §8): when the 95% bootstrap confidence intervals of A and B "
        "overlap, the difference is reported as <b>no difference</b>, whatever the point "
        "estimates say. Metrics without a CI (M6, M9, error count) compare point estimates.</p>",
    ]
    parts.extend(f"<p class='warn'>{esc(w)}</p>" for w in diff.warnings)
    parts.append("<h2>Metrics</h2>")
    parts.append(_metric_table(diff.overall))
    parts.append("<h2>Per category</h2>")
    for category, rows in diff.by_category.items():
        parts.append(f"<h3>{esc(category)}</h3>{_metric_table(rows)}")
    parts.append("<h2>Per-question changes</h2>")
    parts.append(_change_list("Improved in B", diff.improved))
    parts.append(_change_list("Regressed in B", diff.regressed))
    parts.append(_change_list("Mixed (improved and regressed signals)", diff.mixed))
    if diff.only_in_a or diff.only_in_b:
        parts.append(
            f"<p class='warn'>Only in A: {esc(', '.join(diff.only_in_a) or '-')}<br>"
            f"Only in B: {esc(', '.join(diff.only_in_b) or '-')}</p>"
        )
    parts.append("</body></html>")
    return "\n".join(parts)


def write_diff_report(path_a: Path, path_b: Path, out: Path) -> RunDiff:
    """Load two runs, write the HTML diff to ``out`` and return the diff."""
    diff = diff_runs(load_run(path_a), load_run(path_b))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_diff_html(diff), encoding="utf-8")
    return diff
