"""Gold dataset loading and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tipeval.eval.dataset import (
    DatasetError,
    DatasetMissingError,
    expected_refusal,
    file_sha256,
    load_split,
    parse_items,
    split_path,
)


def _line(**overrides: object) -> str:
    record: dict[str, object] = {
        "id": "q0001",
        "question": "Yatan hastada pozisyon ne sıklıkla değiştirilmeli?",
        "gold_answer": "En az iki saatte bir.",
        "supporting_chunk_ids": ["src#0001"],
        "category": "factual",
        "difficulty": "easy",
        "source_ids": ["src"],
        "reviewer": None,
    }
    record.update(overrides)
    return json.dumps(record, ensure_ascii=False)


def test_parse_valid_items_keeps_order_and_skips_blank_lines() -> None:
    items = parse_items(
        [
            _line(),
            "",
            _line(id="q0002", category="out_of_scope", supporting_chunk_ids=[]),
            _line(id="q0003", category="false_premise", difficulty="hard", reviewer="hemşire"),
        ]
    )
    assert [i.id for i in items] == ["q0001", "q0002", "q0003"]
    assert items[0].supporting_chunk_ids == ("src#0001",)
    assert expected_refusal(items[1]) is True
    assert expected_refusal(items[2]) is False


def test_duplicate_ids_rejected_with_line_numbers() -> None:
    with pytest.raises(DatasetError, match=r"<memory>:2: duplicate id 'q0001'.*line 1"):
        parse_items([_line(), _line()])


@pytest.mark.parametrize("category", ["factual", "synthesis", "false_premise"])
def test_answerable_items_need_gold_chunks(category: str) -> None:
    with pytest.raises(DatasetError, match="supporting_chunk_id"):
        parse_items([_line(category=category, supporting_chunk_ids=[])])


@pytest.mark.parametrize(
    "overrides",
    [
        {"category": "medical"},
        {"difficulty": "trivial"},
        {"question": ""},
        {"unexpected": 1},
        {"supporting_chunk_ids": [""]},
    ],
)
def test_schema_violations_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(DatasetError):
        parse_items([_line(**overrides)])


def test_invalid_json_reports_line() -> None:
    with pytest.raises(DatasetError, match=r"x.jsonl:2: invalid JSON"):
        parse_items([_line(), "{not json"], source="x.jsonl")


def test_load_split_and_hash(tmp_path: Path) -> None:
    path = tmp_path / "dev.jsonl"
    path.write_text(_line() + "\n", encoding="utf-8")
    items = load_split("dev", tmp_path)
    assert len(items) == 1
    assert len(file_sha256(path)) == 64


def test_missing_split_explains_schedule(tmp_path: Path) -> None:
    with pytest.raises(DatasetMissingError, match="weeks 4-5"):
        load_split("test", tmp_path)
    with pytest.raises(ValueError):
        split_path("train", tmp_path)
