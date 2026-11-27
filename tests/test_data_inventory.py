"""Tests for the source inventory (FR-1) and `tipeval sources validate`."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pytest
import yaml

from tipeval import cli_data
from tipeval.sources.inventory import (
    InventoryError,
    SourceEntry,
    indexable,
    load_inventory,
    permission_counts,
    validate_inventory,
)


def _entry(source_id: str, permission: str = "open_license", **overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": source_id,
        "title": "Bası Yarası Önleme Rehberi",
        "publisher": "Örnek Yayıncı",
        "url": f"https://example.org/{source_id}",
        "accessed": "2026-11-20",
        "license": "CC-BY-4.0",
        "permission": permission,
        "language": "tr",
        "format": "html",
        "file": f"{source_id}.html",
    }
    row.update(overrides)
    return row


def _write(tmp_path: Path, rows: list[dict[str, Any]], files: list[str]) -> tuple[Path, Path]:
    raw = tmp_path / "raw"
    raw.mkdir()
    for name in files:
        (raw / name).write_text("<p>x</p>", encoding="utf-8")
    inventory = tmp_path / "sources.yaml"
    inventory.write_text(yaml.safe_dump(rows, allow_unicode=True), encoding="utf-8")
    return inventory, raw


def test_load_and_filter_indexable(tmp_path: Path) -> None:
    rows = [
        _entry("a-open"),
        _entry("b-written", "written_permission"),
        _entry("c-unclear", "unclear"),
        _entry("d-denied", "denied"),
    ]
    inventory, raw = _write(tmp_path, rows, ["a-open.html", "b-written.html"])
    entries = load_inventory(inventory)
    assert [entry.id for entry in indexable(entries)] == ["a-open", "b-written"]
    assert permission_counts(entries) == {
        "open_license": 1,
        "written_permission": 1,
        "unclear": 1,
        "denied": 1,
    }
    # Files are only required for indexable sources.
    assert validate_inventory(entries, raw) == []


def test_empty_inventory_file_is_valid(tmp_path: Path) -> None:
    inventory = tmp_path / "sources.yaml"
    inventory.write_text("# header only\n[]\n", encoding="utf-8")
    assert load_inventory(inventory) == []
    inventory.write_text("# nothing\n", encoding="utf-8")
    assert load_inventory(inventory) == []


def test_repository_inventory_loads() -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "sources" / "sources.yaml"
    assert isinstance(load_inventory(path), list)


def test_duplicates_and_missing_files_are_errors(tmp_path: Path) -> None:
    rows = [
        _entry("same-id"),
        _entry("same-id", file="other.html"),
        _entry("missing"),
        _entry("wrong-ext", file="wrong-ext.pdf"),
    ]
    inventory, raw = _write(tmp_path, rows, ["same-id.html", "other.html", "wrong-ext.pdf"])
    errors = validate_inventory(load_inventory(inventory), raw)
    assert any("duplicate id 'same-id'" in error for error in errors)
    assert any("missing: file not found" in error for error in errors)
    assert any("wrong-ext" in error and "html" in error for error in errors)
    assert len(errors) == 3


@pytest.mark.parametrize(
    "override",
    [
        {"id": "Not_Kebab"},
        {"permission": "maybe"},
        {"format": "docx"},
        {"file": "../escape.html"},
        {"accessed": "yesterday"},
        {"unknown_field": 1},
    ],
)
def test_schema_violations_raise(tmp_path: Path, override: dict[str, Any]) -> None:
    inventory, _ = _write(tmp_path, [_entry("ok", **override)], [])
    with pytest.raises(InventoryError):
        load_inventory(inventory)


def test_non_list_inventory_raises(tmp_path: Path) -> None:
    inventory = tmp_path / "sources.yaml"
    inventory.write_text("id: x\n", encoding="utf-8")
    with pytest.raises(InventoryError, match="list"):
        load_inventory(inventory)


def test_entry_path_and_indexable_flag(tmp_path: Path) -> None:
    entry = SourceEntry.model_validate(_entry("x", "unclear"))
    assert entry.path(tmp_path) == tmp_path / "x.html"
    assert not entry.indexable


def _run_validate(inventory: Path, raw: Path) -> int:
    parser = argparse.ArgumentParser()
    cli_data.register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(
        ["sources", "validate", "--inventory", str(inventory), "--raw-dir", str(raw)]
    )
    code: int = args.func(args)
    return code


def test_cli_validate_ok(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [_entry("a-open"), _entry("c-unclear", "unclear")]
    inventory, raw = _write(tmp_path, rows, ["a-open.html"])
    assert _run_validate(inventory, raw) == 0
    out = capsys.readouterr().out
    assert "open_license         1" in out
    assert "unclear              1" in out
    assert "indexable            1" in out


def test_cli_validate_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [_entry("dup"), _entry("dup", file="dup2.html")]
    inventory, raw = _write(tmp_path, rows, ["dup.html", "dup2.html"])
    assert _run_validate(inventory, raw) == 1
    assert "duplicate id 'dup'" in capsys.readouterr().err


def test_cli_validate_schema_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    inventory, raw = _write(tmp_path, [_entry("x", permission="nope")], [])
    assert _run_validate(inventory, raw) == 1
    assert "inventory entry x" in capsys.readouterr().err
