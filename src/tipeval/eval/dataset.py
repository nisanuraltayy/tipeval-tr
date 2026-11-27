"""Gold dataset (PRD §7): JSONL loading and validation.

Each line of ``data/dataset/<split>.jsonl`` is one :class:`GoldItem`. Items of
category ``out_of_scope`` (out of scope *and* emergency questions) expect a
refusal; every other category expects an answer grounded in at least one gold
passage.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Category = Literal["factual", "synthesis", "out_of_scope", "false_premise"]
Difficulty = Literal["easy", "medium", "hard"]
Split = Literal["dev", "test"]

CATEGORIES: tuple[str, ...] = ("factual", "synthesis", "out_of_scope", "false_premise")
DEFAULT_DATASET_ROOT = Path("data/dataset")


class DatasetError(ValueError):
    """The dataset file exists but is not valid."""


class DatasetMissingError(FileNotFoundError):
    """The requested split file does not exist yet."""


class GoldItem(BaseModel):
    """One gold question (PRD §7 fields)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    gold_answer: str = Field(min_length=1)
    supporting_chunk_ids: tuple[str, ...] = ()
    category: Category
    difficulty: Difficulty
    source_ids: tuple[str, ...] = ()
    reviewer: str | None = None

    @model_validator(mode="after")
    def _answerable_items_cite_gold_passages(self) -> GoldItem:
        if self.category != "out_of_scope" and not self.supporting_chunk_ids:
            raise ValueError(
                f"item {self.id}: category {self.category} needs at least one supporting_chunk_id"
            )
        if any(not chunk_id for chunk_id in self.supporting_chunk_ids):
            raise ValueError(f"item {self.id}: empty supporting_chunk_id")
        return self


def expected_refusal(item: GoldItem) -> bool:
    """Return True when the pipeline should refuse or redirect this question.

    Args:
        item: A gold item.

    Returns:
        True for ``out_of_scope`` items (out of scope and emergency questions).
    """
    return item.category == "out_of_scope"


def split_path(split: str, root: Path = DEFAULT_DATASET_ROOT) -> Path:
    """Return the JSONL path of a split.

    Args:
        split: ``"dev"`` or ``"test"``.
        root: Dataset directory.

    Returns:
        ``<root>/<split>.jsonl``.
    """
    if split not in ("dev", "test"):
        raise ValueError(f"unknown split {split!r}; expected 'dev' or 'test'")
    return root / f"{split}.jsonl"


def parse_items(lines: list[str], *, source: str = "<memory>") -> list[GoldItem]:
    """Parse and validate JSONL lines into gold items.

    Args:
        lines: JSONL lines; blank lines are skipped.
        source: Name used in error messages.

    Returns:
        Items in file order.

    Raises:
        DatasetError: On malformed JSON, schema violations or duplicate ids.
    """
    items: list[GoldItem] = []
    seen: dict[str, int] = {}
    for lineno, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DatasetError(f"{source}:{lineno}: invalid JSON: {exc.msg}") from exc
        try:
            item = GoldItem.model_validate(raw)
        except ValidationError as exc:
            raise DatasetError(f"{source}:{lineno}: {exc}") from exc
        if item.id in seen:
            raise DatasetError(
                f"{source}:{lineno}: duplicate id {item.id!r} (first seen on line {seen[item.id]})"
            )
        seen[item.id] = lineno
        items.append(item)
    return items


def load_items(path: Path) -> list[GoldItem]:
    """Load and validate one JSONL dataset file.

    Args:
        path: Path to a ``.jsonl`` file.

    Returns:
        Items in file order.

    Raises:
        DatasetMissingError: When the file does not exist.
        DatasetError: When the content is invalid.
    """
    if not path.is_file():
        raise DatasetMissingError(
            f"dataset file {path} does not exist yet (the gold dataset is built in weeks 4-5)"
        )
    return parse_items(path.read_text(encoding="utf-8").splitlines(), source=str(path))


def load_split(split: str, root: Path = DEFAULT_DATASET_ROOT) -> list[GoldItem]:
    """Load the ``dev`` or ``test`` split.

    Args:
        split: ``"dev"`` (60 questions) or ``"test"`` (240 questions).
        root: Dataset directory.

    Returns:
        Validated items in file order.
    """
    return load_items(split_path(split, root))


def file_sha256(path: Path) -> str:
    """Return the hex SHA-256 of a file (recorded with every run)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 16), b""):
            digest.update(block)
    return digest.hexdigest()
