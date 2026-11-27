"""Source inventory (FR-1).

Every document that may enter the index is listed in ``data/sources/sources.yaml``
with its provenance and licence status. Only sources with an open licence or a
written permission are indexable; ``unclear`` and ``denied`` sources are kept in
the inventory for the audit trail but never parsed (PRD §9).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path, PurePosixPath
from typing import Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

Permission = Literal["open_license", "written_permission", "unclear", "denied"]
SourceFormat = Literal["pdf", "html"]

PERMISSIONS: tuple[str, ...] = get_args(Permission)
INDEXABLE_PERMISSIONS: frozenset[str] = frozenset({"open_license", "written_permission"})
_EXTENSIONS: dict[str, frozenset[str]] = {
    "pdf": frozenset({".pdf"}),
    "html": frozenset({".html", ".htm"}),
}


class InventoryError(ValueError):
    """The inventory file is unreadable or does not match the schema."""


class SourceEntry(BaseModel):
    """One inventory row.

    Attributes:
        id: Kebab-case id, unique in the inventory; prefixes every chunk id.
        title: Document title.
        publisher: Organisation that published the document.
        url: Where the document was downloaded from.
        accessed: Download date.
        license: SPDX licence id or free text.
        permission: Usage permission status; decides indexability.
        language: Language code of the document, e.g. ``tr``.
        format: ``pdf`` or ``html``.
        file: Path of the downloaded copy, relative to ``data/raw/``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
    title: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    url: str = Field(min_length=1)
    accessed: date
    license: str = Field(min_length=1)
    permission: Permission
    language: str = Field(min_length=2)
    format: SourceFormat
    file: str = Field(min_length=1)

    @field_validator("file")
    @classmethod
    def _relative_inside_raw(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("file must be a path relative to data/raw/ without '..'")
        return value

    @property
    def indexable(self) -> bool:
        """True when the permission allows indexing the document."""
        return self.permission in INDEXABLE_PERMISSIONS

    def path(self, raw_dir: Path) -> Path:
        """Return the absolute location of the downloaded file."""
        return raw_dir / self.file


def load_inventory(path: Path) -> list[SourceEntry]:
    """Load and schema-validate the inventory file.

    Args:
        path: Location of ``sources.yaml``.

    Returns:
        Entries in file order (duplicates are reported by ``validate_inventory``).

    Raises:
        InventoryError: The file is missing, not YAML, not a list, or a row is invalid.
    """
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise InventoryError(f"inventory file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise InventoryError(f"inventory is not valid YAML: {exc}") from exc
    if data is None:
        return []
    if not isinstance(data, list):
        raise InventoryError("inventory must be a YAML list of source entries")
    entries: list[SourceEntry] = []
    for position, row in enumerate(data, start=1):
        try:
            entries.append(SourceEntry.model_validate(row))
        except ValidationError as exc:
            label = row.get("id", f"#{position}") if isinstance(row, dict) else f"#{position}"
            raise InventoryError(f"inventory entry {label}: {exc}") from exc
    return entries


def validate_inventory(entries: Sequence[SourceEntry], raw_dir: Path) -> list[str]:
    """Check cross-row rules that the schema cannot express.

    Duplicate ids and duplicate files are always errors. A missing file or a
    file extension that contradicts ``format`` is an error for indexable
    entries only: sources without permission need not be stored at all.

    Args:
        entries: Loaded inventory rows.
        raw_dir: Directory the ``file`` fields are relative to.

    Returns:
        Human-readable error messages; empty when the inventory is valid.
    """
    errors: list[str] = []
    for source_id, count in Counter(entry.id for entry in entries).items():
        if count > 1:
            errors.append(f"duplicate id '{source_id}' ({count} entries)")
    for file, count in Counter(entry.file for entry in entries).items():
        if count > 1:
            errors.append(f"duplicate file '{file}' ({count} entries)")
    for entry in entries:
        if not entry.indexable:
            continue
        if not entry.path(raw_dir).is_file():
            errors.append(f"{entry.id}: file not found: {entry.path(raw_dir)}")
        suffix = PurePosixPath(entry.file).suffix.lower()
        if suffix not in _EXTENSIONS[entry.format]:
            errors.append(f"{entry.id}: file '{entry.file}' does not look like {entry.format}")
    return errors


def indexable(entries: Iterable[SourceEntry]) -> list[SourceEntry]:
    """Keep only entries whose permission allows indexing (PRD §9)."""
    return [entry for entry in entries if entry.indexable]


def permission_counts(entries: Iterable[SourceEntry]) -> dict[str, int]:
    """Count entries per permission status, including statuses with zero entries."""
    counts: Counter[str] = Counter(entry.permission for entry in entries)
    return {permission: counts[permission] for permission in PERMISSIONS}
