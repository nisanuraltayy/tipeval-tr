"""Week-2 model-selection pilot (ADR-0005 §6): loading, gold resolution, scoring."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from tipeval.eval.pilot import (
    PilotError,
    VectorIndex,
    chat_reply_text,
    load_questions,
    parse_env_text,
    rate_limit_headers,
    resolve_gold,
    score_arm,
)
from tipeval.types import Chunk


def _chunk(source: str, ordinal: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{source}#{ordinal:04d}",
        source_id=source,
        ordinal=ordinal,
        text=text,
        heading_path=(),
    )


CHUNKS = [
    _chunk("a", 0, "Hasta en az iki saatte bir planlı şekilde pozisyon değiştirilmelidir."),
    _chunk("a", 1, "Cilt her gün kontrol edilmeli, nemli bölgeler kurulanmalıdır."),
    _chunk("b", 0, "Beslenme desteği protein ve sıvı alımını   kapsamalıdır,\nkilo izlenmelidir."),
]


def _write(tmp_path: Path, rows: list[dict[str, str]]) -> Path:
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", "utf-8")
    return path


def _row(qid: str, source: str, evidence: str) -> dict[str, str]:
    return {
        "id": qid,
        "question": "Annemin pozisyonunu ne sıklıkla değiştirmeliyim?",
        "source_id": source,
        "evidence": evidence,
        "topic": "positioning",
    }


def test_load_questions_reads_rows(tmp_path: Path) -> None:
    path = _write(tmp_path, [_row("p001", "a", "iki saatte bir planlı şekilde pozisyon")])
    [q] = load_questions(path)
    assert q.id == "p001"
    assert q.source_id == "a"


def test_load_questions_rejects_duplicates_and_short_evidence(tmp_path: Path) -> None:
    dup = _write(
        tmp_path,
        [_row("p001", "a", "iki saatte bir planlı şekilde"), _row("p001", "a", "x y z t u v")],
    )
    with pytest.raises(PilotError, match="duplicate"):
        load_questions(dup)
    short = _write(tmp_path, [_row("p001", "a", "iki saatte")])
    with pytest.raises(PilotError, match="line 1"):
        load_questions(short)


def test_load_questions_rejects_bad_json(tmp_path: Path) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text("{not json\n", "utf-8")
    with pytest.raises(PilotError, match="line 1"):
        load_questions(path)


def test_resolve_gold_matches_quote_case_and_whitespace_insensitive(tmp_path: Path) -> None:
    rows = [
        _row("p001", "a", "İKİ SAATTE BİR planlı şekilde pozisyon"),
        _row("p002", "b", "protein ve sıvı alımını kapsamalıdır, kilo izlenmelidir"),
    ]
    gold = resolve_gold(load_questions(_write(tmp_path, rows)), CHUNKS)
    assert gold == {"p001": frozenset({"a#0000"}), "p002": frozenset({"b#0000"})}


def test_resolve_gold_only_searches_the_named_source(tmp_path: Path) -> None:
    rows = [_row("p001", "b", "iki saatte bir planlı şekilde pozisyon")]
    with pytest.raises(PilotError, match="p001"):
        resolve_gold(load_questions(_write(tmp_path, rows)), CHUNKS)


def test_resolve_gold_keeps_every_overlapping_chunk(tmp_path: Path) -> None:
    chunks = [*CHUNKS, _chunk("a", 2, "tekrar: iki saatte bir planlı şekilde pozisyon değiştir")]
    rows = [_row("p001", "a", "iki saatte bir planlı şekilde pozisyon")]
    gold = resolve_gold(load_questions(_write(tmp_path, rows)), chunks)
    assert gold["p001"] == frozenset({"a#0000", "a#0002"})


def test_vector_index_is_exact_and_deterministic() -> None:
    vectors = [[1.0, 0.0], [0.6, 0.8], [0.6, 0.8]]
    index = VectorIndex(CHUNKS, vectors)
    hits = index.dense_search("ignored", [1.0, 0.0], 3)
    assert [c.chunk_id for c, _ in hits] == ["a#0000", "a#0001", "b#0000"]
    assert hits[0][1] == pytest.approx(1.0)
    assert index.dense_search("ignored", [1.0, 0.0], 0) == []


def test_vector_index_rejects_mismatched_shapes() -> None:
    with pytest.raises(PilotError):
        VectorIndex(CHUNKS, [[1.0, 0.0]])
    with pytest.raises(PilotError):
        VectorIndex(CHUNKS, [[1.0, 0.0], [1.0], [0.0, 1.0]])
    index = VectorIndex(CHUNKS, [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    with pytest.raises(PilotError):
        index.dense_search("v", [1.0], 1)


def test_score_arm_recall_mrr_and_candidate_coverage() -> None:
    gold = {"q1": frozenset({"c"}), "q2": frozenset({"z"}), "q3": frozenset({"x"})}
    rankings = {
        "q1": ["a", "b", "c"],
        "q2": ["d", "e"],
        "q3": ["x"],
    }
    score = score_arm("toy", rankings, gold, n_samples=200, seed=7)
    assert score.n == 3
    assert score.recall_at_5.value == pytest.approx(2 / 3)
    assert score.mrr.value == pytest.approx((1 / 3 + 0 + 1) / 3)
    assert score.recall_at_candidates == pytest.approx(2 / 3)
    low, high = score.mrr.ci_low, score.mrr.ci_high
    assert low is not None and high is not None
    assert low <= score.mrr.value <= high
    assert not math.isnan(score.recall_at_5.value)


def test_score_arm_requires_a_ranking_for_every_question() -> None:
    gold = {"q1": frozenset({"c"}), "q2": frozenset({"z"})}
    with pytest.raises(PilotError, match="q2"):
        score_arm("toy", {"q1": ["c"]}, gold)


def test_parse_env_text_keeps_first_uncommented_value() -> None:
    text = (
        "# comment\n"
        "GEN_BASE_URL=https://api.groq.com/openai/v1\n"
        "# GEN_BASE_URL=http://localhost:11434/v1\n"
        "GEN_API_KEY=\n"
        "  JUDGE_API_KEY = abc=def  \n"
        "GEN_BASE_URL=http://ignored\n"
        "not a pair\n"
    )
    env = parse_env_text(text)
    assert env == {
        "GEN_BASE_URL": "https://api.groq.com/openai/v1",
        "GEN_API_KEY": "",
        "JUDGE_API_KEY": "abc=def",
    }


def test_rate_limit_headers_are_filtered_and_lowercased() -> None:
    headers = {
        "X-RateLimit-Limit-Requests": "1000",
        "x-ratelimit-remaining-tokens": "7990",
        "Retry-After": "2",
        "Content-Type": "application/json",
        "Authorization": "Bearer secret",
    }
    assert rate_limit_headers(headers) == {
        "x-ratelimit-limit-requests": "1000",
        "x-ratelimit-remaining-tokens": "7990",
        "retry-after": "2",
    }


def test_chat_reply_text_handles_string_list_and_missing_content() -> None:
    def body(content: object) -> dict[str, object]:
        return {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}

    assert chat_reply_text(body("Merhaba")) == ("Merhaba", "str")
    parts = [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "Cevap"}]
    assert chat_reply_text(body(parts)) == ("Cevap", "list")
    assert chat_reply_text(body(None)) == ("", "none")
    assert chat_reply_text({"error": "x"}) == ("", "missing")


def test_pilot_items_become_valid_gold_items(tmp_path: Path) -> None:
    from tipeval.eval.dataset import parse_items
    from tipeval.eval.pilot import pilot_gold_items

    rows = [_row("p001", "a", "İKİ SAATTE BİR planlı şekilde pozisyon")]
    questions = load_questions(_write(tmp_path, rows))
    gold = resolve_gold(questions, CHUNKS)
    items = pilot_gold_items(questions, gold)
    assert items == [
        {
            "id": "p001",
            "question": questions[0].question,
            "gold_answer": "İKİ SAATTE BİR planlı şekilde pozisyon",
            "supporting_chunk_ids": ["a#0000"],
            "category": "factual",
            "difficulty": "medium",
            "source_ids": ["a"],
            "reviewer": None,
        }
    ]
    [parsed] = parse_items([json.dumps(i, ensure_ascii=False) for i in items])
    assert parsed.supporting_chunk_ids == ("a#0000",)


def test_pilot_items_need_gold_for_every_question(tmp_path: Path) -> None:
    from tipeval.eval.pilot import pilot_gold_items

    questions = load_questions(
        _write(tmp_path, [_row("p001", "a", "iki saatte bir planlı şekilde")])
    )
    with pytest.raises(PilotError, match="p001"):
        pilot_gold_items(questions, {})
