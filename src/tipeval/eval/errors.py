"""Error analysis view (FR-19): group failed questions of a run by cause.

A question may appear in more than one group (for example a missed gold
passage *and* an unsupported claim).
"""

from __future__ import annotations

import html
from collections.abc import Mapping
from typing import Any

from tipeval.eval.report import judge_failed, judge_state

ERROR_GROUPS: dict[str, str] = {
    "passage_not_found": "Gold passage not retrieved (not in the top-k context)",
    "wrong_answer_with_passage": "Gold passage retrieved but the answer is not correct",
    "unnecessary_refusal": "Answerable question refused",
    "unsupported_claim": "Answer contains at least one unsupported claim",
    "missed_refusal": "Out-of-scope / emergency question answered",
    "pipeline_error": "Pipeline raised an exception",
    "judge_error": "LLM judge failed (call error or unparsable reply); M3/M4 miss this question",
}


def classify_errors(run: Mapping[str, Any]) -> dict[str, list[str]]:
    """Return group name to failing question ids (in run order) for every group.

    Args:
        run: A loaded run.json.
    """
    groups: dict[str, list[str]] = {name: [] for name in ERROR_GROUPS}
    for record in run.get("questions", []):
        qid = record["id"]
        if record.get("error"):
            groups["pipeline_error"].append(qid)
            continue
        expects_refusal = record["expected_refusal"]
        refused = record["is_refusal"]
        if not expects_refusal and record.get("gold_in_context") is False:
            groups["passage_not_found"].append(qid)
        if (
            record.get("gold_in_context")
            and not refused
            and _correctness_label(record) in ("partial", "incorrect")
        ):
            groups["wrong_answer_with_passage"].append(qid)
        if not expects_refusal and refused:
            groups["unnecessary_refusal"].append(qid)
        if (record.get("unsupported_claims") or 0) > 0:
            groups["unsupported_claim"].append(qid)
        if expects_refusal and not refused:
            groups["missed_refusal"].append(qid)
        if judge_failed(record):
            groups["judge_error"].append(qid)
    return groups


def _correctness_label(record: Mapping[str, Any]) -> str | None:
    verdict = ((record.get("judge") or {}).get("correctness")) or {}
    label = verdict.get("label")
    return label if isinstance(label, str) else None


def _judge_error_text(record: Mapping[str, Any]) -> str | None:
    judge = record.get("judge") or {}
    messages = [
        f"{kind} judge_error: {verdict.get('error') or 'unknown'}"
        for kind in ("correctness", "faithfulness")
        if (verdict := judge.get(kind) or {}).get("status") == "judge_error"
    ]
    return "; ".join(messages) or None


def _judge_caveat(run: Mapping[str, Any]) -> str | None:
    state = judge_state(run)
    if state == "withheld":
        return (
            "judge failed validation (kappa < 0.60): wrong_answer_with_passage and "
            "unsupported_claim rely on judge labels and are indicative only"
        )
    if state == "unvalidated":
        return "judge not yet validated against human labels"
    if state == "no_judge":
        return "no judge in this run: wrong_answer_with_passage and unsupported_claim are empty"
    return None


def format_errors_text(run: Mapping[str, Any], groups: Mapping[str, list[str]]) -> str:
    """Plain-text grouped counts and ids."""
    lines = [f"Error analysis for {run.get('run_id', '?')} ({len(run.get('questions', []))} q)"]
    caveat = _judge_caveat(run)
    if caveat:
        lines.append(f"note: {caveat}")
    for name, description in ERROR_GROUPS.items():
        ids = groups.get(name, [])
        lines.append(f"{name} ({len(ids)}): {description}")
        if ids:
            lines.append("  " + ", ".join(ids))
    return "\n".join(lines)


def render_errors_html(run: Mapping[str, Any], groups: Mapping[str, list[str]]) -> str:
    """Self-contained HTML error-analysis page with the question, answer and retrieved ids."""
    by_id = {r["id"]: r for r in run.get("questions", [])}
    esc = html.escape
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>Error analysis {esc(str(run.get('run_id', '')))}</title>",
        "<style>body{font-family:system-ui,sans-serif;margin:2rem;max-width:72rem}"
        "table{border-collapse:collapse;width:100%;margin-bottom:1.5rem}"
        "th,td{border:1px solid #ccc;padding:.35rem .5rem;text-align:left;vertical-align:top}"
        "th{background:#f3f3f3}.note{background:#fff4d6;padding:.5rem}"
        "code{font-size:.85em}</style></head><body>",
        f"<h1>Error analysis — {esc(str(run.get('run_id', '')))}</h1>",
    ]
    caveat = _judge_caveat(run)
    if caveat:
        parts.append(f"<p class='note'>{esc(caveat)}</p>")
    parts.append("<table><tr><th>Group</th><th>Description</th><th>Count</th></tr>")
    for name, description in ERROR_GROUPS.items():
        parts.append(
            f"<tr><td><a href='#{name}'>{name}</a></td><td>{esc(description)}</td>"
            f"<td>{len(groups.get(name, []))}</td></tr>"
        )
    parts.append("</table>")
    for name, description in ERROR_GROUPS.items():
        ids = groups.get(name, [])
        parts.append(f"<h2 id='{name}'>{name} ({len(ids)})</h2><p>{esc(description)}</p>")
        if not ids:
            continue
        parts.append(
            "<table><tr><th>id</th><th>category</th><th>question</th><th>decision</th>"
            "<th>answer</th><th>gold chunks</th><th>retrieved</th><th>judge</th></tr>"
        )
        for qid in ids:
            record = by_id[qid]
            retrieved = ", ".join(p["chunk_id"] for p in record.get("retrieved", []))
            verdicts = (_correctness_label(record), _judge_error_text(record))
            judge_text = record.get("error") or "; ".join(v for v in verdicts if v) or "-"
            total_claims = record.get("total_claims")
            if total_claims is not None:
                judge_text += f"; unsupported {record['unsupported_claims']}/{total_claims}"
            parts.append(
                f"<tr><td>{esc(qid)}</td><td>{esc(record['category'])}</td>"
                f"<td>{esc(record['question'])}</td><td>{esc(str(record.get('decision')))}</td>"
                f"<td>{esc(record.get('answer') or '')}</td>"
                f"<td><code>{esc(', '.join(record.get('gold_chunk_ids', [])))}</code></td>"
                f"<td><code>{esc(retrieved)}</code></td><td>{esc(judge_text)}</td></tr>"
            )
        parts.append("</table>")
    parts.append("</body></html>")
    return "\n".join(parts)
