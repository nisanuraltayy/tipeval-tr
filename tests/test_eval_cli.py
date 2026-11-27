"""``tipeval eval ...`` end to end through argparse, on run.json files from the real runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from eval_fakes import FakeChat, canned_judge, config, item, result

from tipeval.cli import main
from tipeval.eval.errors import ERROR_GROUPS
from tipeval.eval.runner import load_run, run_eval
from tipeval.types import Decision, PipelineResult

REPO_ROOT = Path(__file__).resolve().parents[1]
GATE_PATH = REPO_ROOT / "configs" / "gate.yaml"

ITEMS = [
    item("q1", chunks=["a#0001"]),
    item("q2", "out_of_scope"),
    item("q3", "synthesis", chunks=["c#0001"]),
]


def good_answer(question: str) -> PipelineResult:
    if question == "Soru q2?":
        return result(question, decision=Decision.REFUSED_EMERGENCY, citations=())
    gold = {"Soru q1?": "a#0001", "Soru q3?": "c#0001"}[question]
    return result(question, chunk_ids=[gold, "z#0001"])


def bad_answer(question: str) -> PipelineResult:
    if question == "Soru q1?":
        return result(question, chunk_ids=["x#0001", "y#0001"])  # gold passage missed
    if question == "Soru q2?":
        return result(question, chunk_ids=["z#0001"])  # emergency question answered
    return result(question, chunk_ids=["c#0001"])


def gate_rows(out: str) -> dict[str, str]:
    """Metric name to its table line in ``eval gate`` output."""
    lines = out.splitlines()
    assert lines[-2] == "" and lines[-1].startswith("GATE ")
    return {line.split()[1]: line for line in lines[2:-2]}


@pytest.fixture
def runs(tmp_path: Path) -> tuple[Path, Path]:
    """Two run directories written by the real runner: a healthy one and a regressed one."""
    out_dir = tmp_path / "runs"
    run_a = run_eval(config(), ITEMS, good_answer, judge_model=canned_judge(), out_dir=out_dir)
    run_b = run_eval(config(), ITEMS, bad_answer, judge_model=canned_judge(), out_dir=out_dir)
    return run_a.path.parent, run_b.path.parent


def test_gate_passes_healthy_run_and_fails_regressed_run(
    runs: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    run_a, run_b = runs
    capsys.readouterr()

    assert main(["eval", "gate", str(run_a), "--gate", str(GATE_PATH)]) == 0
    out = capsys.readouterr().out
    assert "GATE PASSED" in out
    assert "FAIL" not in out
    kappa_line = next(line for line in out.splitlines() if "judge_kappa" in line)
    assert "SKIP" in kappa_line and "no human labels yet" in kappa_line

    assert main(["eval", "gate", str(run_b / "run.json"), "--gate", str(GATE_PATH)]) == 1
    out = capsys.readouterr().out
    assert out.rstrip().endswith("GATE FAILED")
    failed = {name for name, line in gate_rows(out).items() if " FAIL" in line}
    assert failed == {"recall_at_5", "mrr", "refusal_accuracy"}


def test_gate_uses_configs_gate_yaml_by_default(
    runs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    assert main(["eval", "gate", str(runs[1])]) == 1
    assert "GATE FAILED" in capsys.readouterr().out


def test_diff_writes_html_with_regressed_questions(
    runs: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_a, run_b = runs
    out = tmp_path / "report" / "diff.html"
    capsys.readouterr()
    assert main(["eval", "diff", str(run_a), str(run_b), "--out", str(out)]) == 0
    assert f"diff written to {out}: 0 improved, 2 regressed, 0 mixed questions" in (
        capsys.readouterr().out
    )
    page = out.read_text(encoding="utf-8")
    assert "Regressed in B (2)" in page
    assert "refusal decision correct: 1 → 0" in page
    assert "hit@5: 1 → 0" in page
    assert "<h3>out_of_scope</h3>" in page

    assert main(["eval", "diff", str(run_a), str(run_a), "--out", str(out)]) == 0
    assert "0 improved, 0 regressed, 0 mixed" in capsys.readouterr().out


def test_errors_groups_failures_and_writes_html(
    runs: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_b = runs[1]
    html_path = tmp_path / "errors" / "view.html"
    capsys.readouterr()
    assert main(["eval", "errors", str(run_b), "--html", str(html_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"Error analysis for {run_b.name} (3 q)"
    assert lines[lines.index("passage_not_found (1): " + _desc("passage_not_found")) + 1] == "  q1"
    assert lines[lines.index("missed_refusal (1): " + _desc("missed_refusal")) + 1] == "  q2"
    assert "unnecessary_refusal (0): " + _desc("unnecessary_refusal") in lines
    assert lines[-1] == f"HTML written to {html_path}"
    assert "<h2 id='missed_refusal'>missed_refusal (1)</h2>" in html_path.read_text("utf-8")


def _desc(group: str) -> str:
    return ERROR_GROUPS[group]


def test_agreement_below_threshold_withholds_m3_m4_in_the_gate(
    runs: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run_a = runs[0]
    labels = tmp_path / "human.jsonl"
    labels.write_text(
        '{"id": "q1", "label": "correct"}\n{"id": "q3", "label": "incorrect"}\n', encoding="utf-8"
    )
    capsys.readouterr()
    assert main(["eval", "agreement", str(run_a), "--labels", str(labels)]) == 1
    assert "judge NOT trusted" in capsys.readouterr().out
    validation = load_run(run_a)["judge_validation"]
    assert validation["kappa"] == pytest.approx(0.0)
    assert validation["judge_trusted"] is False
    assert len(validation["labels_sha256"]) == 64

    assert main(["eval", "gate", str(run_a), "--gate", str(GATE_PATH)]) == 1
    rows = gate_rows(capsys.readouterr().out)
    assert (
        "SKIP" in rows["correctness"]
        and "withheld (judge kappa 0.00 < 0.60)" in rows["correctness"]
    )
    assert "SKIP" in rows["unsupported_claim_rate"]
    assert "FAIL" in rows["judge_kappa"]


@pytest.mark.parametrize("split", ["dev", "test"])
def test_run_without_dataset_explains_weeks_4_5(
    split: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(
        [
            "eval",
            "run",
            "--config",
            str(REPO_ROOT / "configs" / "smoke-fake.yaml"),
            "--split",
            split,
            "--dataset-root",
            str(tmp_path / "dataset"),
            "--out-dir",
            str(tmp_path / "runs"),
            "--cache",
            str(tmp_path / "cache" / "llm.sqlite"),
        ]
    )
    assert code == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert str(tmp_path / "dataset" / f"{split}.jsonl") in captured.err
    assert "weeks 4-5" in captured.err
    assert not (tmp_path / "runs").exists()
    assert not (tmp_path / "cache").exists()


def test_missing_or_unsupported_run_file_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["eval", "gate", str(tmp_path / "nope")]) == 1
    assert "does not exist" in capsys.readouterr().err
    bad = tmp_path / "run.json"
    bad.write_text(json.dumps({"schema_version": 0}), encoding="utf-8")
    assert main(["eval", "errors", str(bad)]) == 1
    assert "schema_version" in capsys.readouterr().err


def _raise(system: str, user: str) -> str:
    raise TimeoutError("judge endpoint timed out")


@pytest.mark.parametrize(
    ("reply", "error_text"),
    [
        (lambda system, user: "Bu cevap bence doğru.", "no JSON object in judge reply"),
        (_raise, "judge call failed: TimeoutError: judge endpoint timed out"),
    ],
)
def test_failing_judge_never_passes_the_gate(
    reply: Any, error_text: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    artifact = run_eval(
        config(), ITEMS, good_answer, judge_model=FakeChat(reply), out_dir=tmp_path / "runs"
    )
    run_dir = artifact.path.parent
    # q2 is refused (not judged); q1 and q3 get a judge_error verdict.
    assert artifact.data["totals"]["judge_errors"] == 2
    assert artifact.data["totals"]["errors"] == 0
    assert "(0 errors, 2 judge errors)" in capsys.readouterr().out

    assert main(["eval", "gate", str(run_dir), "--gate", str(GATE_PATH)]) == 1
    rows = gate_rows(capsys.readouterr().out)
    assert " FAIL" in rows["judge_errors"]
    for name in ("correctness", "unsupported_claim_rate"):
        assert "SKIP" in rows[name] and "judge failed on 2 questions" in rows[name]
    failed = {name for name, line in rows.items() if " FAIL" in line}
    assert failed == {"judge_errors"}

    html_path = tmp_path / "errors.html"
    assert main(["eval", "errors", str(run_dir), "--html", str(html_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[lines.index("judge_error (2): " + _desc("judge_error")) + 1] == "  q1, q3"
    assert error_text in html_path.read_text(encoding="utf-8")
