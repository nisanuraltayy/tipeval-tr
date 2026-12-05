"""Draft records -> gold items (data/dataset/AUTHORING.md)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from tipeval.eval.dataset import parse_items
from tipeval.eval.drafts import DraftError, drafts_to_gold, load_drafts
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


def _draft(**overrides: Any) -> dict[str, Any]:
    record: dict[str, Any] = {
        "id": "q0001",
        "question": "Annemi ne sıklıkla çevirmeliyim?",
        "gold_answer": "En az iki saatte bir, planlı olarak çevrilmeli.",
        "category": "factual",
        "difficulty": "easy",
        "topic": "positioning",
        "evidence": [{"source_id": "a", "quote": "İKİ SAATTE BİR planlı şekilde pozisyon"}],
        "notes": "",
    }
    record.update(overrides)
    return record


def _write(tmp_path: Path, records: list[dict[str, Any]]) -> Path:
    path = tmp_path / "dev.draft.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), "utf-8")
    return path


def test_drafts_become_valid_gold_items(tmp_path: Path) -> None:
    synthesis = _draft(
        id="q0002",
        category="synthesis",
        difficulty="hard",
        evidence=[
            {"source_id": "b", "quote": "protein ve sıvı alımını kapsamalıdır, kilo"},
            {"source_id": "a", "quote": "Cilt her gün kontrol edilmeli"},
        ],
        reviewer="H. Yılmaz",
    )
    refusal = _draft(
        id="q0003",
        category="out_of_scope",
        topic="emergency",
        gold_answer="Bu acil bir durum olabilir; hemen bir sağlık kuruluşuna başvurun.",
        evidence=[],
    )
    drafts = load_drafts(_write(tmp_path, [_draft(), synthesis, refusal]))
    items, warnings = drafts_to_gold(drafts, CHUNKS)

    assert warnings == []
    assert items[0] == {
        "id": "q0001",
        "question": "Annemi ne sıklıkla çevirmeliyim?",
        "gold_answer": "En az iki saatte bir, planlı olarak çevrilmeli.",
        "supporting_chunk_ids": ["a#0000"],
        "category": "factual",
        "difficulty": "easy",
        "source_ids": ["a"],
        "reviewer": None,
    }
    assert items[1]["supporting_chunk_ids"] == ["a#0001", "b#0000"]
    assert items[1]["source_ids"] == ["a", "b"]
    assert items[1]["reviewer"] == "H. Yılmaz"
    assert items[2]["supporting_chunk_ids"] == []
    assert items[2]["source_ids"] == []
    # The output never carries the verbatim quotes, topic or notes (licence policy).
    assert all(set(item) == set(items[0]) for item in items)
    parsed = parse_items([json.dumps(i, ensure_ascii=False) for i in items])
    assert [p.id for p in parsed] == ["q0001", "q0002", "q0003"]


def test_unmatched_quotes_are_all_reported(tmp_path: Path) -> None:
    drafts = load_drafts(
        _write(
            tmp_path,
            [
                _draft(evidence=[{"source_id": "b", "quote": "iki saatte bir planlı şekilde"}]),
                _draft(
                    id="q0002",
                    evidence=[
                        {"source_id": "a", "quote": "Cilt her gün kontrol edilmeli"},
                        {"source_id": "a", "quote": "bu cümle hiçbir kaynakta geçmiyor"},
                    ],
                ),
            ],
        )
    )
    with pytest.raises(DraftError) as excinfo:
        drafts_to_gold(drafts, CHUNKS)
    message = str(excinfo.value)
    assert "q0001 evidence 1" in message
    assert "q0002 evidence 2" in message
    assert "q0002 evidence 1" not in message


@pytest.mark.parametrize(
    ("overrides", "fragment"),
    [
        ({"evidence": []}, "needs at least one evidence"),
        ({"category": "synthesis"}, "needs at least two evidence"),
        ({"category": "out_of_scope", "topic": "emergency"}, "must have no evidence"),
        ({"topic": "cooking"}, "topic"),
        ({"evidence": [{"source_id": "a", "quote": "iki saatte bir"}]}, "at least 5 words"),
        ({"extra": 1}, "extra"),
        ({"category": "opinion"}, "category"),
    ],
)
def test_invalid_drafts_name_the_line(
    tmp_path: Path, overrides: dict[str, Any], fragment: str
) -> None:
    with pytest.raises(DraftError, match="line 1") as excinfo:
        load_drafts(_write(tmp_path, [_draft(**overrides)]))
    assert fragment in str(excinfo.value)


def test_duplicate_ids_and_bad_json_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(DraftError, match="line 2: duplicate id 'q0001'"):
        load_drafts(_write(tmp_path, [_draft(), _draft()]))
    path = tmp_path / "broken.jsonl"
    path.write_text("\n{not json\n", "utf-8")
    with pytest.raises(DraftError, match="line 2"):
        load_drafts(path)


def test_copied_quotes_are_warned_about(tmp_path: Path) -> None:
    copied = _draft(
        question="İki saatte bir planlı şekilde pozisyon değiştirmek doğru mu?",
        gold_answer="Evet, iki saatte bir planlı şekilde pozisyon değiştirilmelidir.",
    )
    items, warnings = drafts_to_gold(load_drafts(_write(tmp_path, [copied])), CHUNKS)
    assert len(items) == 1
    assert warnings == [
        "q0001: question contains evidence 1 verbatim",
        "q0001: gold_answer contains evidence 1 verbatim",
    ]
