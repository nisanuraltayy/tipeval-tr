"""Draft records -> gold items for ``data/dataset/<split>.jsonl``.

Authors write draft records (``data/dataset/AUTHORING.md``) that quote each
supporting passage verbatim. The quotes are source text, so drafts stay in the
gitignored ``data/dataset/drafts/``. :func:`drafts_to_gold` resolves every quote
to the chunks of the current index that contain it and writes records that
carry only chunk ids and the author's own text.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from tipeval.eval.dataset import Category, Difficulty
from tipeval.eval.pilot import MIN_EVIDENCE_WORDS, normalize_text, resolve_quotes
from tipeval.types import Chunk

Topic = Literal[
    "positioning",
    "skin_care",
    "moisture_incontinence",
    "nutrition_hydration",
    "support_surfaces",
    "devices",
    "risk_assessment",
    "staging_recognition",
    "wound_care",
    "education_caregiver",
    "emergency",
    "other",
]


class DraftError(ValueError):
    """A draft file is invalid, or a quote matches no chunk."""


class DraftEvidence(BaseModel):
    """One verbatim quote from one source."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    source_id: str = Field(min_length=1)
    quote: str

    @field_validator("quote")
    @classmethod
    def _long_enough(cls, value: str) -> str:
        if len(value.split()) < MIN_EVIDENCE_WORDS:
            raise ValueError(f"quote must have at least {MIN_EVIDENCE_WORDS} words")
        return value


class DraftItem(BaseModel):
    """One draft record (the gold item fields plus evidence, topic and notes)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    gold_answer: str = Field(min_length=1)
    category: Category
    difficulty: Difficulty
    topic: Topic
    evidence: tuple[DraftEvidence, ...] = ()
    notes: str = ""
    reviewer: str | None = None

    @model_validator(mode="after")
    def _evidence_matches_category(self) -> DraftItem:
        count = len(self.evidence)
        if self.category == "out_of_scope" and count:
            raise ValueError("an out_of_scope item must have no evidence")
        if self.category == "synthesis" and count < 2:
            raise ValueError("a synthesis item needs at least two evidence quotes")
        if self.category in ("factual", "false_premise") and count < 1:
            raise ValueError(f"a {self.category} item needs at least one evidence quote")
        return self


def load_drafts(path: Path) -> list[DraftItem]:
    """Read and validate a draft JSONL file.

    Raises:
        DraftError: On invalid JSON, an invalid record or a duplicate id; the
            message names the line.
    """
    drafts: list[DraftItem] = []
    seen: dict[str, int] = {}
    for lineno, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            draft = DraftItem.model_validate(json.loads(line))
        except json.JSONDecodeError as exc:
            raise DraftError(f"{path}: line {lineno}: invalid JSON: {exc.msg}") from exc
        except ValidationError as exc:
            raise DraftError(f"{path}: line {lineno}: {exc}") from exc
        if draft.id in seen:
            first = seen[draft.id]
            raise DraftError(
                f"{path}: line {lineno}: duplicate id {draft.id!r} (first seen on line {first})"
            )
        seen[draft.id] = lineno
        drafts.append(draft)
    return drafts


def _copy_warnings(draft: DraftItem) -> list[str]:
    warnings: list[str] = []
    for field in ("question", "gold_answer"):
        text = normalize_text(getattr(draft, field))
        for number, evidence in enumerate(draft.evidence, start=1):
            if normalize_text(evidence.quote) in text:
                warnings.append(f"{draft.id}: {field} contains evidence {number} verbatim")
    return warnings


def drafts_to_gold(
    drafts: Sequence[DraftItem], chunks: Sequence[Chunk]
) -> tuple[list[dict[str, Any]], list[str]]:
    """Resolve every quote to chunk ids and build gold-item records.

    Args:
        drafts: Validated draft records.
        chunks: Chunks of the index version the eval runs against.

    Returns:
        The gold-item records (fields of :class:`tipeval.eval.dataset.GoldItem`
        only; quotes, topics and notes are dropped) and warnings for questions
        or gold answers that contain an evidence quote verbatim.

    Raises:
        DraftError: When any quote matches no chunk of its source; the message
            lists every such quote as ``<id> evidence <n>``.
    """
    quotes = [
        (f"{draft.id} evidence {number}", evidence.source_id, evidence.quote)
        for draft in drafts
        for number, evidence in enumerate(draft.evidence, start=1)
    ]
    found, missing = resolve_quotes(quotes, chunks)
    if missing:
        raise DraftError(f"quote not found in any chunk of its source: {', '.join(missing)}")
    items: list[dict[str, Any]] = []
    warnings: list[str] = []
    for draft in drafts:
        chunk_ids: set[str] = set()
        for number in range(1, len(draft.evidence) + 1):
            chunk_ids |= found[f"{draft.id} evidence {number}"]
        items.append(
            {
                "id": draft.id,
                "question": draft.question,
                "gold_answer": draft.gold_answer,
                "supporting_chunk_ids": sorted(chunk_ids),
                "category": draft.category,
                "difficulty": draft.difficulty,
                "source_ids": sorted({e.source_id for e in draft.evidence}),
                "reviewer": draft.reviewer,
            }
        )
        warnings.extend(_copy_warnings(draft))
    return items, warnings
