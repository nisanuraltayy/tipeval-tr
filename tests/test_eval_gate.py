"""CI regression gate (FR-18): PASS / FAIL / SKIP per rule, exit code, PRD thresholds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from eval_fakes import metric, synthetic_run

from tipeval.eval.gate import (
    GateConfig,
    GateRule,
    evaluate_gate,
    format_gate_table,
    gate_passed,
    load_gate,
    run_gate,
)

GATE_PATH = Path(__file__).resolve().parents[1] / "configs" / "gate.yaml"


def _statuses(run: dict[str, Any]) -> dict[str, str]:
    return {row.metric: row.status for row in evaluate_gate(run, load_gate(GATE_PATH))}


def _row(run: dict[str, Any], name: str) -> Any:
    return next(r for r in evaluate_gate(run, load_gate(GATE_PATH)) if r.metric == name)


def _with_metric(name: str, value: float) -> dict[str, Any]:
    run = synthetic_run()
    run["metrics"] = {**run["metrics"], name: metric(value, value, value)}
    return run


def test_gate_file_holds_prd_section_4_thresholds() -> None:
    rules = {r.metric: (r.op, r.value) for r in load_gate(GATE_PATH).rules}
    assert rules["recall_at_5"] == (">=", 0.85)
    assert rules["mrr"] == (">=", 0.70)
    assert rules["correctness"] == (">=", 0.80)
    assert rules["unsupported_claim_rate"] == ("<=", 0.05)
    assert rules["refusal_accuracy"] == (">=", 0.95)
    assert rules["judge_kappa"] == (">=", 0.60)
    assert rules["latency_p95_s"] == ("<=", 4.0)
    assert rules["cost_per_question_usd"] == ("<=", 0.01)
    # M9: 300 questions in <= 15 min and <= 5 USD, expressed per question.
    assert rules["eval_wall_time_s_per_question"] == ("<=", 3.0)
    assert rules["eval_cost_per_question_usd"][1] == pytest.approx(5 / 300, abs=1e-6)
    assert rules["question_errors"] == ("<=", 0)
    assert rules["judge_errors"] == ("<=", 0)


def test_healthy_run_passes_every_rule(capsys: pytest.CaptureFixture[str]) -> None:
    run = synthetic_run()
    assert set(_statuses(run).values()) == {"PASS"}
    assert run_gate(run, GATE_PATH) == 0
    out = capsys.readouterr().out
    assert "GATE PASSED" in out
    assert "FAIL" not in out


def test_threshold_is_inclusive() -> None:
    assert _statuses(_with_metric("recall_at_5", 0.85))["recall_at_5"] == "PASS"
    assert _statuses(_with_metric("unsupported_claim_rate", 0.05))["unsupported_claim_rate"] == (
        "PASS"
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("recall_at_5", 0.84),
        ("mrr", 0.5),
        ("correctness", 0.79),
        ("unsupported_claim_rate", 0.06),
        ("refusal_accuracy", 0.94),
        ("latency_p95_s", 4.1),
        ("cost_per_question_usd", 0.011),
    ],
)
def test_regressed_metric_fails_the_gate(
    name: str, value: float, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _with_metric(name, value)
    statuses = _statuses(run)
    assert statuses[name] == "FAIL"
    assert [m for m, s in statuses.items() if s == "FAIL"] == [name]
    assert run_gate(run, GATE_PATH) == 1
    out = capsys.readouterr().out
    assert "GATE FAILED" in out


def test_totals_based_rules() -> None:
    slow = synthetic_run(
        totals={**synthetic_run()["totals"], "wall_time_s": 1200.0, "total_cost_usd": 6.0}
    )
    statuses = _statuses(slow)
    assert statuses["eval_wall_time_s_per_question"] == "FAIL"
    assert statuses["eval_cost_per_question_usd"] == "FAIL"
    erroring = synthetic_run(totals={**synthetic_run()["totals"], "errors": 1})
    assert _statuses(erroring)["question_errors"] == "FAIL"


def test_withheld_judge_skips_m3_m4_and_fails_m6() -> None:
    run = synthetic_run(
        judge_validation={"kappa": 0.4, "n": 100, "judge_trusted": False, "threshold": 0.6},
    )
    # Even a failing M3 value must not be compared while the judge is withheld.
    run["metrics"]["correctness"] = metric(0.1, 0.05, 0.15)
    correctness = _row(run, "correctness")
    assert (correctness.status, correctness.actual) == ("SKIP", "-")
    assert "withheld" in correctness.note and "0.40" in correctness.note
    assert _row(run, "unsupported_claim_rate").status == "SKIP"
    assert _row(run, "judge_kappa").status == "FAIL"
    assert not gate_passed(evaluate_gate(run, load_gate(GATE_PATH)))


def test_unvalidated_judge_is_gated_but_marked() -> None:
    run = synthetic_run(judge_validation={"kappa": None, "n": 0, "judge_trusted": None})
    correctness = _row(run, "correctness")
    assert correctness.status == "PASS"
    assert correctness.note == "unvalidated judge"
    kappa = _row(run, "judge_kappa")
    assert (kappa.status, kappa.note) == ("SKIP", "no human labels yet")
    assert gate_passed(evaluate_gate(run, load_gate(GATE_PATH)))


def test_unavailable_metrics_skip_never_pass() -> None:
    run = synthetic_run(
        judge_enabled=False,
        judge_validation={"kappa": None, "n": 0, "judge_trusted": None},
        eval={"retrieval_enabled": False, "recall_k": 5},
    )
    run["metrics"] = {
        **run["metrics"],
        "recall_at_5": None,
        "mrr": None,
        "correctness": None,
        "unsupported_claim_rate": None,
    }
    rows = {r.metric: r for r in evaluate_gate(run, load_gate(GATE_PATH))}
    assert (rows["recall_at_5"].status, rows["recall_at_5"].note) == (
        "SKIP",
        "retrieval mode none",
    )
    assert rows["mrr"].status == "SKIP"
    assert (rows["correctness"].status, rows["correctness"].note) == (
        "SKIP",
        "no judge configured",
    )
    assert (rows["judge_kappa"].status, rows["judge_kappa"].note) == ("SKIP", "no judge")
    assert gate_passed(list(rows.values()))


def test_table_lists_every_rule_with_status() -> None:
    rows = evaluate_gate(_with_metric("mrr", 0.5), load_gate(GATE_PATH))
    table = format_gate_table(rows)
    lines = table.splitlines()
    assert lines[0].split() == ["code", "metric", "rule", "actual", "status", "note"]
    assert set(lines[1]) <= {"-", " "}
    mrr_line = next(line for line in lines if " mrr " in line)
    assert "FAIL" in mrr_line and ">= 0.700" in mrr_line and "0.500" in mrr_line
    assert len([line for line in lines if line.startswith("M")]) == len(rows) - 2
    assert lines[-1] == "GATE FAILED"


def test_custom_gate_and_validation(tmp_path: Path) -> None:
    path = tmp_path / "gate.yaml"
    path.write_text(
        "version: 1\nrules:\n  - {metric: over_refusal_rate, op: '<', value: 0.01}\n",
        encoding="utf-8",
    )
    gate = load_gate(path)
    assert gate == GateConfig(rules=(GateRule(metric="over_refusal_rate", op="<", value=0.01),))
    assert [r.status for r in evaluate_gate(synthetic_run(), gate)] == ["FAIL"]

    path.write_text("rules:\n  - {metric: accuracy, op: '>=', value: 0.5}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown gate metric"):
        load_gate(path)
    path.write_text("rules:\n  - {metric: mrr, op: '==', value: 0.5}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_gate(path)


def test_judge_errors_fail_the_gate_and_explain_m3_m4_skip() -> None:
    run = synthetic_run(totals={**synthetic_run()["totals"], "judge_errors": 4})
    run["metrics"] = {**run["metrics"], "correctness": None, "unsupported_claim_rate": None}
    rows = {r.metric: r for r in evaluate_gate(run, load_gate(GATE_PATH))}
    assert (rows["judge_errors"].status, rows["judge_errors"].actual) == ("FAIL", "4")
    for name in ("correctness", "unsupported_claim_rate"):
        assert (rows[name].status, rows[name].note) == ("SKIP", "judge failed on 4 questions")
    assert not gate_passed(list(rows.values()))


def test_judge_errors_counted_from_records_of_older_runs() -> None:
    totals = {k: v for k, v in synthetic_run()["totals"].items() if k != "judge_errors"}
    broken = {"correctness": None, "faithfulness": {"status": "judge_error", "error": "x"}}
    run = synthetic_run(
        totals=totals,
        questions=[{"id": "q1", "judge": broken}, {"id": "q2", "judge": None}],
    )
    assert _row(run, "judge_errors").status == "FAIL"
    assert _row(run, "judge_errors").actual == "1"
