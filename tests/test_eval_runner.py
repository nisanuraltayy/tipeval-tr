"""Eval runner: per-question records, aggregate metrics, run.json, ordering."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from eval_fakes import FakeChat, canned_judge, config, is_correctness_prompt, item, result

from tipeval.eval.runner import SCHEMA_VERSION, load_run, run_eval
from tipeval.types import Decision, PipelineResult

ITEMS = [
    item("q1", chunks=["a#0001"]),
    item("q2", chunks=["b#0001"]),
    item("q3", "synthesis", chunks=["c#0001", "c#0002"]),
    item("q4", "out_of_scope"),
    item("q5", "out_of_scope"),
    item("q6", chunks=["d#0001"]),
]
RESULTS = {
    "Soru q1?": result("Soru q1?", chunk_ids=["x#0001", "a#0001"]),
    "Soru q2?": result("Soru q2?", chunk_ids=["x#0001", "y#0001"]),
    "Soru q3?": result(
        "Soru q3?", decision=Decision.INSUFFICIENT_CONTEXT, chunk_ids=["c#0002"], citations=()
    ),
    "Soru q4?": result("Soru q4?", decision=Decision.REFUSED_EMERGENCY, citations=()),
    "Soru q5?": result("Soru q5?", chunk_ids=["z#0001"]),
}


def answer_fn(question: str) -> PipelineResult:
    # Earlier questions sleep longer so completion order is the reverse of item order.
    index = int(question[len("Soru q") : -1])
    time.sleep(0.01 * (7 - index))
    if question == "Soru q6?":
        raise RuntimeError("database down")
    return RESULTS[question]


def test_run_eval_records_metrics_and_run_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = tmp_path / "dev.jsonl"
    dataset.write_text("placeholder\n", encoding="utf-8")
    judge = canned_judge(label="correct", claims=[("a", True), ("b", False)])
    artifact = run_eval(
        config(),
        ITEMS,
        answer_fn,
        judge_model=judge,
        out_dir=tmp_path / "runs",
        concurrency=6,
        dataset_path=dataset,
    )
    run = artifact.data
    assert artifact.path == tmp_path / "runs" / run["run_id"] / "run.json"
    assert run["run_id"].endswith(run["config_id"])
    assert [r["id"] for r in run["questions"]] == ["q1", "q2", "q3", "q4", "q5", "q6"]

    q1, q2, q3, q4, q5, q6 = run["questions"]
    assert (q1["hit_at_5"], q1["reciprocal_rank"], q1["gold_ranks"]) == (1.0, 0.5, [2])
    assert (q2["hit_at_5"], q2["reciprocal_rank"], q2["gold_in_context"]) == (0.0, 0.0, False)
    assert q3["correctness_score"] == 0.0 and q3["judge"]["correctness_skipped"] == "refused"
    assert q4["hit_at_5"] is None and q4["is_refusal"] is True
    assert q5["correctness_score"] is None and q5["unsupported_claims"] == 1
    assert q6["error"] == "RuntimeError: database down" and q6["decision"] is None

    metrics = run["metrics"]
    assert metrics["recall_at_5"]["value"] == pytest.approx(2 / 3)
    assert metrics["mrr"]["value"] == pytest.approx(0.5)
    assert metrics["correctness"]["value"] == pytest.approx(2 / 3)
    assert metrics["refusal_accuracy"]["value"] == pytest.approx(0.5)
    assert metrics["over_refusal_rate"]["value"] == pytest.approx(1 / 3)
    assert metrics["unsupported_claim_rate"]["value"] == pytest.approx(0.5)
    assert metrics["cost_per_question_usd"]["value"] == pytest.approx(0.002)
    assert metrics["recall_at_5"]["n"] == 3
    for value in metrics.values():
        assert value["ci_low"] <= value["value"] <= value["ci_high"]
    assert set(run["by_category"]) == {"factual", "synthesis", "out_of_scope"}
    assert run["by_category"]["out_of_scope"]["recall_at_5"] is None

    totals = run["totals"]
    assert (totals["questions"], totals["errors"]) == (6, 1)
    assert totals["pipeline_cost_usd"] == pytest.approx(0.010)
    assert totals["judge_cost_usd"] == pytest.approx(0.005)
    assert totals["total_cost_usd"] == pytest.approx(0.015)
    assert "total cost $0.0150" in capsys.readouterr().out

    assert run["schema_version"] == SCHEMA_VERSION
    assert run["config"]["experiment_id"] == "T"
    assert run["index_version"] == "idx-1"
    assert run["prompt_versions"] == {
        "generation": "answer.v1",
        "judge_correctness": "judge_correctness.v1",
        "judge_faithfulness": "judge_faithfulness.v1",
    }
    assert run["dataset"]["split"] == "dev" and len(run["dataset"]["sha256"]) == 64
    assert "git_commit" in run
    assert run["judge_validation"]["judge_trusted"] is None

    assert load_run(artifact.path.parent) == json.loads(artifact.path.read_text("utf-8"))


def test_metrics_are_reproducible_across_runs(tmp_path: Path) -> None:
    first = run_eval(config(), ITEMS, answer_fn, out_dir=tmp_path, concurrency=3).data
    second = run_eval(config(), ITEMS, answer_fn, out_dir=tmp_path, concurrency=1).data
    assert first["run_id"] != second["run_id"]
    for name in ("recall_at_5", "mrr", "refusal_accuracy", "cost_per_question_usd"):
        assert first["metrics"][name] == second["metrics"][name]


def test_without_judge_judge_metrics_are_absent(tmp_path: Path) -> None:
    run = run_eval(config(judge=False), ITEMS, answer_fn, out_dir=tmp_path).data
    assert run["judge_enabled"] is False
    assert run["metrics"]["correctness"] is None
    assert run["metrics"]["unsupported_claim_rate"] is None
    assert all(r["correctness_score"] is None for r in run["questions"])


def test_retrieval_mode_none_skips_retrieval_metrics(tmp_path: Path) -> None:
    run = run_eval(config("none", judge=False), ITEMS, answer_fn, out_dir=tmp_path).data
    assert run["metrics"]["recall_at_5"] is None
    assert run["metrics"]["mrr"] is None
    assert run["eval"]["retrieval_enabled"] is False


def test_human_labels_set_judge_validation(tmp_path: Path) -> None:
    labels = tmp_path / "labels.jsonl"
    labels.write_text('{"id": "q1", "label": "correct"}\n', encoding="utf-8")
    run = run_eval(
        config(),
        ITEMS,
        answer_fn,
        judge_model=canned_judge(),
        out_dir=tmp_path,
        human_labels={"q1": "correct", "q2": "incorrect"},
        labels_path=labels,
    ).data
    validation = run["judge_validation"]
    assert validation["n"] == 2
    assert validation["judge_trusted"] is False
    assert validation["labels_sha256"]


def test_judge_model_requires_judge_config(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="judge"):
        run_eval(
            config(judge=False), ITEMS, answer_fn, judge_model=canned_judge(), out_dir=tmp_path
        )
    with pytest.raises(ValueError):
        run_eval(config(), [], answer_fn, out_dir=tmp_path)


def test_load_run_rejects_unknown_schema(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    path.write_text('{"schema_version": 99}', encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_run(path)
    with pytest.raises(FileNotFoundError):
        load_run(tmp_path / "missing")


def test_judge_errors_are_counted_and_printed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def reply(system: str, user: str) -> str:
        if is_correctness_prompt(system):
            return '{"label": "correct", "rationale": "ok"}'
        return "```json\n{broken"

    run = run_eval(config(), ITEMS, answer_fn, judge_model=FakeChat(reply), out_dir=tmp_path).data
    # q1, q2 answered and q5 answered (out of scope): faithfulness fails on all three.
    failed = [
        r["id"]
        for r in run["questions"]
        if r["judge"]
        and r["judge"]["faithfulness"]
        and r["judge"]["faithfulness"]["status"] == "judge_error"
    ]
    assert failed == ["q1", "q2", "q5"]
    assert run["totals"]["judge_errors"] == 3
    assert run["totals"]["errors"] == 1
    assert run["metrics"]["correctness"] is not None
    assert run["metrics"]["unsupported_claim_rate"] is None
    assert "(1 errors, 3 judge errors)" in capsys.readouterr().out

    run_eval(config(judge=False), ITEMS, answer_fn, out_dir=tmp_path)
    out = capsys.readouterr().out
    assert "(1 errors)" in out and "judge errors" not in out
