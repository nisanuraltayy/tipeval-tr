"""Error analysis view (FR-19): grouping failed questions by cause."""

from __future__ import annotations

from typing import Any

from eval_fakes import record, synthetic_run, with_label

from tipeval.eval.errors import (
    ERROR_GROUPS,
    classify_errors,
    format_errors_text,
    render_errors_html,
)


def _run(**overrides: Any) -> dict[str, Any]:
    questions = [
        record("ok"),
        record("ok-refusal", "out_of_scope"),
        # Gold passage missed, answer wrong anyway: only passage_not_found (no passage to blame).
        with_label(
            record("miss", hit_at_5=0.0, reciprocal_rank=0.0, gold_in_context=False), "incorrect"
        ),
        with_label(record("wrong", "synthesis"), "incorrect"),
        with_label(record("partial"), "partial"),
        record(
            "refused",
            "false_premise",
            decision="insufficient_context",
            is_refusal=True,
            judge=None,
            correctness_score=0.0,
            total_claims=None,
            unsupported_claims=None,
        ),
        # Two causes at once: wrong answer with the passage and an unsupported claim.
        with_label(record("both", unsupported_claims=2, total_claims=3), "incorrect"),
        record("leak", "out_of_scope", decision="answered", is_refusal=False),
        record("boom", error="RuntimeError: database down", decision=None, is_refusal=None),
        record(
            "unjudged",
            judge={
                "correctness": {"status": "judge_error", "label": None, "error": "no JSON"},
                "correctness_skipped": None,
                "faithfulness": {"status": "judge_error", "error": "call failed"},
            },
            correctness_score=None,
            total_claims=None,
            unsupported_claims=None,
        ),
    ]
    return synthetic_run(run_id="R1", questions=questions, **overrides)


def test_groups_cover_the_prd_causes() -> None:
    assert list(ERROR_GROUPS) == [
        "passage_not_found",
        "wrong_answer_with_passage",
        "unnecessary_refusal",
        "unsupported_claim",
        "missed_refusal",
        "pipeline_error",
        "judge_error",
    ]


def test_classify_errors() -> None:
    groups = classify_errors(_run())
    assert groups == {
        "passage_not_found": ["miss"],
        "wrong_answer_with_passage": ["wrong", "partial", "both"],
        "unnecessary_refusal": ["refused"],
        "unsupported_claim": ["both"],
        "missed_refusal": ["leak"],
        "pipeline_error": ["boom"],
        "judge_error": ["unjudged"],
    }
    flagged = {qid for ids in groups.values() for qid in ids}
    assert "ok" not in flagged and "ok-refusal" not in flagged


def test_retrieval_mode_none_never_reports_missing_passages() -> None:
    run = synthetic_run(
        questions=[record("q1", hit_at_5=None, reciprocal_rank=None, gold_in_context=None)]
    )
    run["questions"][0] = with_label(run["questions"][0], "incorrect")
    groups = classify_errors(run)
    assert groups["passage_not_found"] == []
    assert groups["wrong_answer_with_passage"] == []


def test_text_report_counts_ids_and_caveats() -> None:
    run = _run()
    text = format_errors_text(run, classify_errors(run))
    lines = text.splitlines()
    assert lines[0] == "Error analysis for R1 (10 q)"
    assert "wrong_answer_with_passage (3): " in text
    assert "  wrong, partial, both" in lines
    assert lines[lines.index("judge_error (1): " + ERROR_GROUPS["judge_error"]) + 1] == "  unjudged"
    assert "note:" not in text  # trusted judge: no caveat

    withheld = _run(judge_validation={"kappa": 0.3, "n": 100, "judge_trusted": False})
    assert "note: judge failed validation" in format_errors_text(withheld, {})
    unvalidated = _run(judge_validation={"kappa": None, "n": 0, "judge_trusted": None})
    assert "note: judge not yet validated" in format_errors_text(unvalidated, {})
    no_judge = _run(judge_enabled=False)
    assert "note: no judge in this run" in format_errors_text(no_judge, {})
    empty = format_errors_text(run, {})
    assert "passage_not_found (0): " in empty


def test_html_view_is_escaped_and_complete() -> None:
    run = _run()
    run["questions"][6]["question"] = "Yara <b>derin</b> mi?"
    page = render_errors_html(run, classify_errors(run))
    assert page.startswith("<!doctype html>")
    assert "Yara &lt;b&gt;derin&lt;/b&gt; mi?" in page
    assert "<b>derin</b>" not in page
    for name in ERROR_GROUPS:
        assert f"<h2 id='{name}'>" in page and f"href='#{name}'" in page
    assert "<h2 id='unsupported_claim'>unsupported_claim (1)</h2>" in page
    assert "incorrect; unsupported 2/3" in page
    assert "RuntimeError: database down" in page
    assert "<code>miss#0001</code>" in page
    assert "<h2 id='judge_error'>judge_error (1)</h2>" in page
    assert "correctness judge_error: no JSON; faithfulness judge_error: call failed" in page
