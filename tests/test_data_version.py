"""Tests for content-addressed index versions (FR-4)."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import pytest

from tipeval.config import ChunkingSpec, EmbeddingSpec, IndexSpec
from tipeval.index.version import VERSION_LENGTH, file_sha256, index_version, source_manifest
from tipeval.sources.inventory import SourceEntry


def _entry(source_id: str) -> SourceEntry:
    return SourceEntry(
        id=source_id,
        title="Başlık",
        publisher="Yayıncı",
        url="https://example.org",
        accessed=date(2026, 11, 20),
        license="CC-BY-4.0",
        permission="open_license",
        language="tr",
        format="html",
        file=f"{source_id}.html",
    )


def _setup(tmp_path: Path) -> list[SourceEntry]:
    for name, body in (("b-src", "<p>ikinci</p>"), ("a-src", "<p>birinci</p>")):
        (tmp_path / f"{name}.html").write_text(body, encoding="utf-8")
    return [_entry("b-src"), _entry("a-src")]


def test_file_sha256(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(b"bas\xc4\xb1")
    assert file_sha256(path) == hashlib.sha256(b"bas\xc4\xb1").hexdigest()


def test_manifest_sorted_by_id(tmp_path: Path) -> None:
    manifest = source_manifest(_setup(tmp_path), tmp_path)
    assert [row["id"] for row in manifest] == ["a-src", "b-src"]
    assert manifest[0]["sha256"] == file_sha256(tmp_path / "a-src.html")


def test_version_is_stable_and_order_independent(tmp_path: Path) -> None:
    entries = _setup(tmp_path)
    spec = IndexSpec()
    first = index_version(source_manifest(entries, tmp_path), spec)
    second = index_version(source_manifest(list(reversed(entries)), tmp_path), spec)
    assert first == second
    assert len(first) == VERSION_LENGTH
    assert all(char in "0123456789abcdef" for char in first)


def test_version_changes_with_inputs(tmp_path: Path) -> None:
    entries = _setup(tmp_path)
    manifest = source_manifest(entries, tmp_path)
    base = index_version(manifest, IndexSpec())

    variants = {
        "chunking": index_version(manifest, IndexSpec(chunking=ChunkingSpec(strategy="heading"))),
        "embedding kind": index_version(manifest, IndexSpec(embedding=EmbeddingSpec(kind="fake"))),
        "embedding model": index_version(
            manifest, IndexSpec(embedding=EmbeddingSpec(kind="fake", model="m1"))
        ),
        "sources": index_version(manifest[:1], IndexSpec()),
    }
    (tmp_path / "a-src.html").write_text("<p>değişti</p>", encoding="utf-8")
    variants["content"] = index_version(source_manifest(entries, tmp_path), IndexSpec())

    assert base not in variants.values()
    assert len(set(variants.values())) == len(variants)


def test_version_changes_with_parser_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = source_manifest(_setup(tmp_path), tmp_path)
    before = index_version(manifest, IndexSpec())
    monkeypatch.setattr("tipeval.index.version.PARSER_VERSION", "999")
    assert index_version(manifest, IndexSpec()) != before
