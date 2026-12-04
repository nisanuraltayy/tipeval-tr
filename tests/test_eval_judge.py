"""LLM judge parsing, routing and the M6 agreement rule."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from eval_fakes import FakeChat, canned_judge, is_correctness_prompt, result

from tipeval.eval.judge import (
    REPO_ROOT,
    Judge,
    JudgeOutputError,
    agreement,
    extract_json_object,
    format_cited_passages,
    load_human_labels,
    load_prompt,
    parse_correctness,
    parse_faithfulness,
)


def test_extract_json_handles_fences_prose_and_braces_in_strings() -> None:
    assert extract_json_object('{"label": "correct"}') == {"label": "correct"}
    fenced = 'Sonuç:\n```json\n{"label": "partial", "rationale": "eksik {detay}"}\n```'
    assert extract_json_object(fenced)["rationale"] == "eksik {detay}"
    prose = 'I think {not json} then {"label": "incorrect"} trailing'
    assert extract_json_object(prose) == {"label": "incorrect"}
    with pytest.raises(JudgeOutputError):
        extract_json_object("Bu konuda kaynaklarda bilgi bulamadım.")


def test_parse_correctness_labels_and_turkish_aliases() -> None:
    verdict = parse_correctness('{"label": "Partial", "rationale": "missing frequency"}')
    assert (verdict.status, verdict.label, verdict.score) == ("judged", "partial", 0.5)
    assert parse_correctness('{"label": "doğru"}').score == 1.0
    assert parse_correctness('{"label": "yanlış"}').score == 0.0


@pytest.mark.parametrize(
    "reply", ["not json at all", '{"label": "maybe"}', '{"rationale": "x"}', '{"label": 1}']
)
def test_malformed_correctness_becomes_judge_error(reply: str) -> None:
    verdict = parse_correctness(reply)
    assert verdict.status == "judge_error"
    assert verdict.score is None
    assert verdict.error


def test_parse_faithfulness_counts_claims() -> None:
    reply = json.dumps(
        {
            "claims": [
                {
                    "claim": "Pozisyon iki saatte bir değiştirilir.",
                    "supported": True,
                    "passages": [1],
                },
                {"claim": "Masaj önerilir.", "supported": False, "passages": []},
                {"claim": "Cilt kuru tutulur.", "supported": True, "passages": [2, True]},
            ]
        },
        ensure_ascii=False,
    )
    verdict = parse_faithfulness(reply)
    assert verdict.status == "judged"
    assert (verdict.total_claims, verdict.unsupported_claims) == (3, 1)
    assert verdict.unsupported_rate == pytest.approx(1 / 3)
    assert verdict.claims[2].passages == (2,)
    assert parse_faithfulness('{"claims": []}').unsupported_rate == 0.0


def test_parse_faithfulness_recovers_claims_from_broken_json() -> None:
    # Shape seen from gemini-3.5-flash-lite on 2026-12-04: each claim object is
    # followed by a stray `"passages": [...], "supported": ...}` fragment, so the
    # reply as a whole is not valid JSON.
    reply = (
        '{"claims": [{"claim": "Maske yüze uygun seçilmeli", "supported": true, "passages": [2]},'
        ' "passages": [2], "supported": true}, {"claim": "Cilt kuru tutulmalı",'
        ' "supported": true, "passages": [3]}, "passages": [3], "supported": true},'
        ' {"claim": "Pozisyon 2-3 saatte bir değiştirilmeli", "supported": false,'
        ' "passages": []}]}'
    )
    verdict = parse_faithfulness(reply)
    assert verdict.status == "judged"
    assert verdict.recovered is True
    assert [c.claim for c in verdict.claims] == [
        "Maske yüze uygun seçilmeli",
        "Cilt kuru tutulmalı",
        "Pozisyon 2-3 saatte bir değiştirilmeli",
    ]
    assert [c.passages for c in verdict.claims] == [(2,), (3,), ()]
    assert (verdict.total_claims, verdict.unsupported_claims) == (3, 1)
    assert verdict.to_dict()["recovered"] is True


def test_parse_faithfulness_recovers_a_bare_claim_object() -> None:
    verdict = parse_faithfulness(
        '{"claim": "Cilt kuru tutulmalı", "supported": true, "passages": [1]}'
    )
    assert verdict.status == "judged"
    assert verdict.recovered is True
    assert verdict.total_claims == 1


def test_valid_faithfulness_reply_is_not_marked_recovered() -> None:
    verdict = parse_faithfulness('{"claims": [{"claim": "x", "supported": true, "passages": [1]}]}')
    assert verdict.recovered is False
    assert verdict.to_dict()["recovered"] is False


@pytest.mark.parametrize(
    "reply",
    [
        "Pasaj 1 [1]",
        '{"claims": "none"}',
        '{"claims": [{"claim": "x"}]}',
        '{"claims": [{"claim": "x", "supported": "yes"}]}',
        '{"claims": [1]}',
    ],
)
def test_malformed_faithfulness_becomes_judge_error(reply: str) -> None:
    verdict = parse_faithfulness(reply)
    assert verdict.status == "judge_error"
    assert verdict.unsupported_rate is None


def test_prompt_files_load_and_render_completely() -> None:
    correctness = load_prompt("prompts/judge_correctness.v1.md")
    faithfulness = load_prompt(REPO_ROOT / "prompts/judge_faithfulness.v1.md")
    assert correctness.version == "judge_correctness.v1"
    assert faithfulness.version == "judge_faithfulness.v1"
    system, user = correctness.render(question="S?", gold_answer="G", answer="A")
    assert "{{" not in system + user and "G" in user
    system, user = faithfulness.render(question="S?", answer="A", passages="[1] P")
    assert "{{" not in system + user and "[1] P" in user
    with pytest.raises(KeyError):
        correctness.render(question="S?")


def test_load_prompt_rejects_missing_sections(tmp_path: Path) -> None:
    bad = tmp_path / "x.v1.md"
    bad.write_text("## System\nonly system\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_prompt(bad)


def test_cited_passages_only_and_out_of_range_ignored() -> None:
    res = result("S?", chunk_ids=["a#0001", "b#0002", "c#0003"])
    text = format_cited_passages(res.passages, [3, 1, 9, 3])
    assert text == "[1] Pasaj a#0001\n\n[3] Pasaj c#0003"
    assert "no passages" in format_cited_passages(res.passages, [])


def _judge(model: FakeChat) -> Judge:
    return Judge(model)


def test_refused_answer_is_not_judged() -> None:
    model = canned_judge()
    out = _judge(model).judge(
        question="S?",
        gold_answer="G",
        answer="Reddedildi",
        refused=True,
        expects_refusal=False,
        passages=(),
        citations=(),
    )
    assert out.correctness is None and out.faithfulness is None
    assert out.correctness_skipped == "refused"
    assert model.calls == []


def test_answered_out_of_scope_gets_faithfulness_only() -> None:
    model = canned_judge(claims=[("a", True), ("b", False)])
    res = result("S?", chunk_ids=["a#0001"])
    out = _judge(model).judge(
        question="S?",
        gold_answer="G",
        answer="A [1]",
        refused=False,
        expects_refusal=True,
        passages=res.passages,
        citations=res.citations,
    )
    assert out.correctness is None and out.correctness_skipped == "refusal_expected"
    assert out.faithfulness is not None and out.faithfulness.unsupported_claims == 1
    assert len(model.calls) == 1
    assert "[1] Pasaj a#0001" in model.calls[0][1]


def test_answerable_answer_gets_both_verdicts_and_usage() -> None:
    model = canned_judge(label="partial")
    res = result("S?", chunk_ids=["a#0001"])
    out = _judge(model).judge(
        question="S?",
        gold_answer="G",
        answer="A [1]",
        refused=False,
        expects_refusal=False,
        passages=res.passages,
        citations=res.citations,
    )
    assert out.correctness is not None and out.correctness.score == 0.5
    assert out.usage.cost_usd == pytest.approx(0.002)
    payload = out.to_dict()
    assert payload["correctness"]["label"] == "partial"
    assert payload["faithfulness"]["total_claims"] == 1


def test_model_exception_is_recorded_not_raised() -> None:
    def boom(system: str, user: str) -> str:
        if is_correctness_prompt(system):
            raise TimeoutError("judge timed out")
        return '{"claims": []}'

    out = _judge(FakeChat(boom)).judge(
        question="S?",
        gold_answer="G",
        answer="A",
        refused=False,
        expects_refusal=False,
        passages=(),
        citations=(),
    )
    assert out.correctness is not None and out.correctness.status == "judge_error"
    assert "TimeoutError" in (out.correctness.error or "")
    assert out.faithfulness is not None and out.faithfulness.status == "judged"


def _run(labels: dict[str, str | None]) -> dict:
    return {
        "questions": [
            {"id": qid, "judge": {"correctness": {"label": label}} if label else None}
            for qid, label in labels.items()
        ]
    }


def test_agreement_kappa_over_overlap() -> None:
    run = _run({"q1": "correct", "q2": "correct", "q3": "incorrect", "q4": "partial", "q5": None})
    human = {
        "q1": "correct",
        "q2": "incorrect",
        "q3": "incorrect",
        "q4": "partial",
        "q5": "correct",
        "q9": "correct",
    }
    result_ = agreement(run, human)
    assert result_.n == 4
    # judge c,c,i,p vs human c,i,i,p: p_o = .75, p_e = (2*1 + 1*2 + 1*1)/16 = 5/16
    assert result_.kappa == pytest.approx((0.75 - 5 / 16) / (1 - 5 / 16))
    assert result_.judge_trusted is True
    assert result_.confusion["correct"]["incorrect"] == 1


def test_agreement_below_threshold_and_without_labels() -> None:
    run = _run({"q1": "correct", "q2": "incorrect"})
    low = agreement(run, {"q1": "incorrect", "q2": "correct"})
    assert low.kappa is not None and low.kappa < 0.6
    assert low.judge_trusted is False
    none = agreement(run, {})
    assert (none.kappa, none.n, none.judge_trusted) == (None, 0, None)


def test_load_human_labels(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text('{"id": "q1", "label": "correct"}\n\n{"id": "q2", "label": "partial"}\n')
    assert load_human_labels(path) == {"q1": "correct", "q2": "partial"}
    path.write_text('{"id": "q1", "label": "good"}\n')
    with pytest.raises(ValueError):
        load_human_labels(path)
    path.write_text('{"id": "q1", "label": "correct"}\n{"id": "q1", "label": "correct"}\n')
    with pytest.raises(ValueError, match="duplicate"):
        load_human_labels(path)
