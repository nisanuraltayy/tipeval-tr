"""Run diff (FR-17): CI-overlap rule, per-category breakdown, per-question changes, HTML."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from eval_fakes import metric, record, synthetic_run, with_label

from tipeval.eval.diff import (
    NO_DIFFERENCE,
    ci_overlap,
    compare_values,
    diff_runs,
    question_changes,
    render_diff_html,
    write_diff_report,
)
from tipeval.eval.metrics import MetricValue
from tipeval.eval.report import METRICS_BY_NAME
from tipeval.eval.runner import write_run

RECALL = METRICS_BY_NAME["recall_at_5"]
LATENCY = METRICS_BY_NAME["latency_p95_s"]


def _verdicts(rows: list[Any]) -> dict[str, str]:
    return {row.metric.name: row.verdict for row in rows}


def test_ci_overlap() -> None:
    assert ci_overlap(MetricValue(0.5, 0.4, 0.6, 10), MetricValue(0.7, 0.6, 0.8, 10)) is True
    assert ci_overlap(MetricValue(0.5, 0.4, 0.55, 10), MetricValue(0.7, 0.6, 0.8, 10)) is False
    assert ci_overlap(MetricValue(0.5, None, None, 10), MetricValue(0.7, 0.6, 0.8, 10)) is None


def test_overlapping_cis_are_no_difference_whatever_the_point_estimates() -> None:
    delta, verdict, reason = compare_values(
        RECALL, MetricValue(0.70, 0.60, 0.80, 50), MetricValue(0.78, 0.69, 0.88, 50)
    )
    assert delta == pytest.approx(0.08)
    assert (verdict, reason) == ("no difference", NO_DIFFERENCE)


def test_disjoint_cis_respect_metric_direction() -> None:
    low = MetricValue(0.5, 0.45, 0.55, 50)
    high = MetricValue(0.9, 0.85, 0.95, 50)
    assert compare_values(RECALL, low, high)[1] == "better"
    assert compare_values(RECALL, high, low)[1] == "worse"
    # Latency: lower is better.
    assert compare_values(LATENCY, high, low)[1] == "better"
    assert compare_values(LATENCY, low, high)[1] == "worse"


def test_metrics_without_ci_and_unavailable_or_withheld_metrics() -> None:
    kappa = METRICS_BY_NAME["judge_kappa"]
    no_ci_a, no_ci_b = MetricValue(0.6, None, None, 100), MetricValue(0.7, None, None, 100)
    assert compare_values(kappa, no_ci_a, no_ci_b)[1:] == (
        "better",
        "point estimates only (no CI for this metric)",
    )
    assert compare_values(kappa, no_ci_a, no_ci_a)[1] == "no difference"
    assert compare_values(RECALL, None, no_ci_b) == (
        None,
        "not comparable",
        "metric unavailable in one run",
    )
    assert compare_values(RECALL, no_ci_a, no_ci_b, b_presentable=False)[1] == "not comparable"


def test_question_changes() -> None:
    base = record("q1")
    worse_retrieval = record("q1", hit_at_5=0.0, reciprocal_rank=0.0)
    assert question_changes(base, worse_retrieval, judge_comparable=True) == (
        [],
        ["hit@5: 1 → 0", "reciprocal rank: 1 → 0"],
    )
    refused = record("q1", is_refusal=True, decision="insufficient_context")
    ups, downs = question_changes(refused, base, judge_comparable=True)
    assert ups == ["refusal decision correct: 0 → 1"] and downs == []
    partial = with_label(base, "partial")
    assert question_changes(base, partial, judge_comparable=True)[1] == ["correctness: 1 → 0.5"]
    assert question_changes(base, partial, judge_comparable=False) == ([], [])
    claims = record("q1", unsupported_claims=1)
    assert question_changes(base, claims, judge_comparable=True)[1] == ["unsupported claims: 0 → 1"]
    errored = record("q1", error="RuntimeError: boom")
    assert question_changes(base, errored, judge_comparable=True) == (
        [],
        ["pipeline error introduced"],
    )
    assert question_changes(errored, base, judge_comparable=True) == (
        ["pipeline error fixed"],
        [],
    )
    assert question_changes(errored, errored, judge_comparable=True) == ([], [])


def _pair() -> tuple[dict[str, Any], dict[str, Any]]:
    questions_a = [
        record("q1"),
        record("q2", hit_at_5=0.0, reciprocal_rank=0.0, gold_in_context=False),
        with_label(record("q3", "synthesis"), "partial"),
        record("q4", "out_of_scope"),
        record("q5"),
        record("only-a"),
    ]
    questions_b = [
        record("q1", hit_at_5=0.0, reciprocal_rank=0.0, gold_in_context=False),
        record("q2"),
        # Correctness improves (partial -> correct) but an unsupported claim appears: mixed.
        record("q3", "synthesis", unsupported_claims=1),
        record("q4", "out_of_scope"),
        record("q5"),
        record("only-b"),
    ]
    run_a = synthetic_run(
        run_id="A-run",
        questions=questions_a,
        by_category={
            "factual": {"recall_at_5": metric(0.6, 0.4, 0.8), "mrr": metric(0.6, 0.4, 0.8)},
            "synthesis": {"recall_at_5": metric(1.0, 1.0, 1.0)},
        },
    )
    run_b = synthetic_run(
        run_id="B-run",
        questions=questions_b,
        by_category={
            "factual": {"recall_at_5": metric(0.95, 0.9, 1.0), "mrr": metric(0.7, 0.5, 0.9)},
            "synthesis": {"recall_at_5": metric(1.0, 1.0, 1.0)},
            "out_of_scope": {"refusal_accuracy": metric(1.0, 1.0, 1.0)},
        },
    )
    run_b["metrics"] = {
        **run_b["metrics"],
        "recall_at_5": metric(0.6, 0.5, 0.7),  # disjoint from A's [0.85, 0.95]: worse
        "mrr": metric(0.78, 0.72, 0.84),  # overlaps A's [0.7, 0.8]: no difference
        "latency_p95_s": metric(1.0, 0.8, 1.2),  # disjoint, lower: better
    }
    return run_a, run_b


def test_diff_runs_overall_and_per_category() -> None:
    run_a, run_b = _pair()
    diff = diff_runs(run_a, run_b)
    overall = _verdicts(diff.overall)
    assert overall["recall_at_5"] == "worse"
    assert overall["mrr"] == "no difference"
    assert overall["latency_p95_s"] == "better"
    assert overall["correctness"] == "no difference"
    assert overall["question_errors"] == "no difference"

    assert list(diff.by_category) == ["factual", "synthesis", "out_of_scope"]
    factual = _verdicts(diff.by_category["factual"])
    assert factual == {"recall_at_5": "better", "mrr": "no difference"}
    assert _verdicts(diff.by_category["synthesis"]) == {"recall_at_5": "no difference"}
    assert _verdicts(diff.by_category["out_of_scope"]) == {"refusal_accuracy": "not comparable"}
    assert diff.warnings == []


def test_diff_runs_question_lists() -> None:
    diff = diff_runs(*_pair())
    assert [c.id for c in diff.improved] == ["q2"]
    assert [c.id for c in diff.regressed] == ["q1"]
    assert [c.id for c in diff.mixed] == ["q3"]
    q3 = diff.mixed[0]
    assert q3.improvements == ("correctness: 0.5 → 1",)
    assert q3.regressions == ("unsupported claims: 0 → 1",)
    assert q3.category == "synthesis"
    assert (diff.only_in_a, diff.only_in_b) == (["only-a"], ["only-b"])


def test_withheld_judge_metrics_are_not_compared() -> None:
    run_a, run_b = _pair()
    run_b["judge_validation"] = {"kappa": 0.3, "n": 100, "judge_trusted": False, "threshold": 0.6}
    run_b["dataset"] = {**run_b["dataset"], "sha256": "0" * 64, "split": "test"}
    diff = diff_runs(run_a, run_b)
    rows = {row.metric.name: row for row in diff.overall}
    for name in ("correctness", "unsupported_claim_rate"):
        assert rows[name].verdict == "not comparable"
        assert rows[name].b_text.startswith("withheld (judge kappa 0.30 < 0.60)")
    assert rows["judge_kappa"].verdict == "worse"
    assert any("sha256 differs" in w for w in diff.warnings)
    assert any("different dataset splits" in w for w in diff.warnings)
    assert any(w.startswith("Run B: M3/M4 withheld") for w in diff.warnings)
    # Judge signals are no longer compared per question: q3 only keeps its retrieval change.
    assert [c.id for c in diff.mixed] == []


def test_unvalidated_judge_is_flagged() -> None:
    run_a, run_b = _pair()
    run_a["judge_validation"] = {"kappa": None, "n": 0, "judge_trusted": None}
    diff = diff_runs(run_a, run_b)
    assert "Run A: judge not yet validated against human labels." in diff.warnings
    assert {r.metric.name: r for r in diff.overall}["correctness"].a_text.endswith("(unvalidated)")


def test_html_is_self_contained_and_escaped() -> None:
    run_a, run_b = _pair()
    run_b["questions"][0]["id"] = "<script>alert(1)</script>"
    run_a["questions"][0]["id"] = "<script>alert(1)</script>"
    page = render_diff_html(diff_runs(run_a, run_b))
    assert page.startswith("<!doctype html>")
    assert "<script" not in page
    assert "&lt;script&gt;" in page
    assert not re.search(r"""(src|href)=['"]?(https?:)?//""", page)
    assert "<link" not in page
    assert "<style>" in page
    assert "no difference" in page and "B worse" in page and "B better" in page
    assert "<h3>factual</h3>" in page and "<h3>out_of_scope</h3>" in page
    assert "Improved in B (1)" in page and "Regressed in B (1)" in page
    assert "Only in A: only-a" in page
    assert "A-run vs B-run" in page


def test_write_diff_report_from_run_files(tmp_path: Path) -> None:
    run_a, run_b = _pair()
    path_a = write_run(tmp_path / "a", run_a)
    write_run(tmp_path / "b", run_b)
    out = tmp_path / "reports" / "diff.html"
    diff = write_diff_report(path_a, tmp_path / "b", out)
    assert out.is_file()
    assert [c.id for c in diff.regressed] == ["q1"]
    assert "Run diff" in out.read_text(encoding="utf-8")
