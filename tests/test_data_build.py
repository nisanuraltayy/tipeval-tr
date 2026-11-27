"""Tests for build_index with an in-memory store and a fake embedder (no database)."""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from tipeval import cli_data
from tipeval.config import ExperimentConfig
from tipeval.index.build import EMBED_BATCH_SIZE, build_index, embed_chunks
from tipeval.index.store import IndexStore
from tipeval.sources.inventory import InventoryError
from tipeval.types import Chunk, Usage


class MemoryStore:
    """In-memory stand-in for IndexStore's build-time methods."""

    def __init__(self) -> None:
        self.versions: dict[str, dict[str, Any]] = {}
        self.chunks: dict[str, list[Chunk]] = {}
        self.embeddings: dict[str, list[tuple[str, str, Sequence[float]]]] = {}

    def has_version(self, index_version: str) -> bool:
        return index_version in self.versions

    @contextmanager
    def transaction(self) -> Iterator[None]:
        yield

    def create_version(
        self, index_version: str, *, config: dict[str, Any], source_manifest: Sequence[Any]
    ) -> None:
        self.versions[index_version] = {"config": config, "manifest": list(source_manifest)}

    def insert_chunks(self, index_version: str, chunks: Sequence[Chunk]) -> None:
        self.chunks.setdefault(index_version, []).extend(chunks)

    def insert_embeddings(
        self, index_version: str, model: str, embeddings: Sequence[tuple[str, Sequence[float]]]
    ) -> None:
        self.embeddings.setdefault(index_version, []).extend(
            (chunk_id, model, vector) for chunk_id, vector in embeddings
        )


class CountingEmbedder:
    model_id = "fake-embedder"

    def __init__(self) -> None:
        self.batches: list[int] = []

    def embed(self, texts: Sequence[str]) -> tuple[list[list[float]], Usage]:
        self.batches.append(len(texts))
        return [[float(len(text)), 1.0] for text in texts], Usage(input_tokens=len(texts))


def _config(embedding: bool) -> ExperimentConfig:
    data: dict[str, Any] = {
        "experiment_id": "B",
        "name": "test",
        "retrieval": {"mode": "dense" if embedding else "bm25"},
        "index": {"chunking": {"strategy": "fixed", "size_words": 5, "overlap_words": 1}},
        "generation": {"model": {"kind": "fake"}},
    }
    if embedding:
        data["index"]["embedding"] = {"kind": "fake", "model": "fake-embedder"}
    return ExperimentConfig.model_validate(data)


def _sources(tmp_path: Path) -> tuple[Path, Path]:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "rehber.html").write_text(
        "<h1>Bası Yarası</h1><p>" + " ".join(f"kelime{n}" for n in range(30)) + "</p>",
        encoding="utf-8",
    )
    rows = [
        {
            "id": "rehber",
            "title": "Rehber",
            "publisher": "Yayıncı",
            "url": "https://example.org",
            "accessed": "2026-11-20",
            "license": "CC-BY-4.0",
            "permission": "open_license",
            "language": "tr",
            "format": "html",
            "file": "rehber.html",
        },
        {
            "id": "belirsiz",
            "title": "Belirsiz",
            "publisher": "Yayıncı",
            "url": "https://example.org/x",
            "accessed": "2026-11-20",
            "license": "unknown",
            "permission": "unclear",
            "language": "tr",
            "format": "pdf",
            "file": "belirsiz.pdf",
        },
    ]
    inventory = tmp_path / "sources.yaml"
    inventory.write_text(yaml.safe_dump(rows), encoding="utf-8")
    return inventory, raw


def _build(
    config: ExperimentConfig,
    inventory: Path,
    raw: Path,
    store: MemoryStore,
    embedder: CountingEmbedder | None,
) -> str:
    return build_index(
        config,
        inventory_path=inventory,
        raw_dir=raw,
        store=cast(IndexStore, store),
        embedder=embedder,
    )


def test_build_with_embeddings_is_idempotent(tmp_path: Path) -> None:
    inventory, raw = _sources(tmp_path)
    store, embedder = MemoryStore(), CountingEmbedder()
    config = _config(embedding=True)
    version = _build(config, inventory, raw, store, embedder)
    chunks = store.chunks[version]
    assert chunks and all(chunk.source_id == "rehber" for chunk in chunks)
    assert chunks[0].heading_path == ("Bası Yarası",)
    assert [row[0] for row in store.embeddings[version]] == [c.chunk_id for c in chunks]
    assert {row[1] for row in store.embeddings[version]} == {"fake-embedder"}
    stored = store.versions[version]
    assert stored["config"]["embedder_model_id"] == "fake-embedder"
    assert [row["id"] for row in stored["manifest"]] == ["rehber"]
    calls = len(embedder.batches)

    assert _build(config, inventory, raw, store, embedder) == version
    assert len(embedder.batches) == calls  # nothing re-embedded
    assert len(store.chunks[version]) == len(chunks)


def test_build_without_embedding(tmp_path: Path) -> None:
    inventory, raw = _sources(tmp_path)
    store = MemoryStore()
    version = _build(_config(embedding=False), inventory, raw, store, None)
    assert store.chunks[version]
    assert version not in store.embeddings
    assert store.versions[version]["config"]["embedder_model_id"] is None


def test_build_rejects_embedder_mismatch(tmp_path: Path) -> None:
    inventory, raw = _sources(tmp_path)
    with pytest.raises(ValueError, match="no embedder"):
        _build(_config(embedding=True), inventory, raw, MemoryStore(), None)
    with pytest.raises(ValueError, match="not set"):
        _build(_config(embedding=False), inventory, raw, MemoryStore(), CountingEmbedder())


def test_build_rejects_invalid_inventory(tmp_path: Path) -> None:
    inventory, raw = _sources(tmp_path)
    (raw / "rehber.html").unlink()
    with pytest.raises(InventoryError, match="file not found"):
        _build(_config(embedding=False), inventory, raw, MemoryStore(), None)


def test_build_requires_indexable_sources(tmp_path: Path) -> None:
    inventory = tmp_path / "sources.yaml"
    inventory.write_text("[]\n", encoding="utf-8")
    with pytest.raises(InventoryError, match="no indexable"):
        _build(_config(embedding=False), inventory, tmp_path, MemoryStore(), None)


def test_embed_chunks_batches_of_64() -> None:
    chunks = [Chunk(f"s#{n:04d}", "s", n, f"metin {n}") for n in range(150)]
    embedder = CountingEmbedder()
    vectors, usage = embed_chunks(embedder, chunks)
    assert EMBED_BATCH_SIZE == 64
    assert embedder.batches == [64, 64, 22]
    assert len(vectors) == 150
    assert usage.input_tokens == 150


def test_embed_chunks_rejects_short_response() -> None:
    class Broken:
        model_id = "broken"

        def embed(self, texts: Sequence[str]) -> tuple[list[list[float]], Usage]:
            return [], Usage()

    with pytest.raises(ValueError, match="0 vectors for 1 texts"):
        embed_chunks(Broken(), [Chunk("s#0000", "s", 0, "x")])


def _run_cli(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    cli_data.register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    code: int = args.func(args)
    return code


def test_cli_commands_need_database_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    config = tmp_path / "b.yaml"
    config.write_text(
        yaml.safe_dump(_config(embedding=False).model_dump(mode="json")), encoding="utf-8"
    )
    assert _run_cli(["index", "build", "--config", str(config)]) == 1
    assert _run_cli(["index", "list"]) == 1
    assert _run_cli(["db", "migrate"]) == 1
    assert capsys.readouterr().err.count("DATABASE_URL is not set") == 3
