"""Build one content-addressed index version (FR-4).

inventory -> indexable sources -> parse -> chunk -> embed (batches of 64) ->
store, all in one database transaction. Building is idempotent: when the
computed version already exists nothing is parsed or embedded again.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tipeval.config import ExperimentConfig
from tipeval.index.store import IndexStore
from tipeval.index.version import index_version, source_manifest
from tipeval.ingest.chunk import chunk_document
from tipeval.ingest.parse import PARSER_VERSION, parse_source
from tipeval.llm.base import Embedder
from tipeval.sources.inventory import (
    InventoryError,
    indexable,
    load_inventory,
    validate_inventory,
)
from tipeval.types import Chunk, Usage

EMBED_BATCH_SIZE = 64

logger = logging.getLogger(__name__)


def embed_chunks(
    embedder: Embedder, chunks: Sequence[Chunk], batch_size: int = EMBED_BATCH_SIZE
) -> tuple[list[list[float]], Usage]:
    """Embed chunk texts in batches.

    Args:
        embedder: Embedding model.
        chunks: Chunks to embed, in order.
        batch_size: Texts per embedder call.

    Returns:
        One vector per chunk (same order) and the summed usage.

    Raises:
        ValueError: The embedder returned a different number of vectors than texts.
    """
    vectors: list[list[float]] = []
    usage = Usage()
    for start in range(0, len(chunks), batch_size):
        batch = [chunk.text for chunk in chunks[start : start + batch_size]]
        batch_vectors, batch_usage = embedder.embed(batch)
        if len(batch_vectors) != len(batch):
            raise ValueError(
                f"embedder returned {len(batch_vectors)} vectors for {len(batch)} texts"
            )
        vectors.extend(batch_vectors)
        usage = usage + batch_usage
    return vectors, usage


def build_index(
    config: ExperimentConfig,
    *,
    inventory_path: Path,
    raw_dir: Path,
    store: IndexStore,
    embedder: Embedder | None,
) -> str:
    """Build (or reuse) the index version for an experiment config.

    Args:
        config: Experiment whose ``index`` spec defines chunking and embedding.
        inventory_path: ``data/sources/sources.yaml``.
        raw_dir: ``data/raw/``.
        store: Index storage.
        embedder: Required when ``config.index.embedding`` is set, else must be None.

    Returns:
        The index version (existing or newly built).

    Raises:
        InventoryError: The inventory is invalid or has no indexable source.
        ValueError: Embedder presence does not match the config, or chunking
            produced duplicate chunk ids.
    """
    spec = config.index
    if spec.embedding is not None and embedder is None:
        raise ValueError("config.index.embedding is set but no embedder was given")
    if spec.embedding is None and embedder is not None:
        raise ValueError("an embedder was given but config.index.embedding is not set")

    entries = load_inventory(inventory_path)
    errors = validate_inventory(entries, raw_dir)
    if errors:
        raise InventoryError("invalid inventory:\n" + "\n".join(errors))
    sources = indexable(entries)
    if not sources:
        raise InventoryError("no indexable sources (open_license or written_permission)")

    manifest = source_manifest(sources, raw_dir)
    version = index_version(manifest, spec)
    if store.has_version(version):
        logger.info("index version %s already exists; reusing it", version)
        return version

    chunks = [
        chunk
        for entry in sorted(sources, key=lambda entry: entry.id)
        for chunk in chunk_document(parse_source(entry, raw_dir), spec.chunking)
    ]
    duplicates = [cid for cid, count in Counter(c.chunk_id for c in chunks).items() if count > 1]
    if duplicates:
        raise ValueError(f"duplicate chunk ids: {duplicates[:5]}")

    stored_config: dict[str, Any] = {
        "index": spec.model_dump(mode="json"),
        "parser_version": PARSER_VERSION,
        "embedder_model_id": None,
    }
    embeddings: list[tuple[str, Sequence[float]]] = []
    if embedder is not None:
        vectors, usage = embed_chunks(embedder, chunks)
        embeddings = [
            (chunk.chunk_id, vector) for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        stored_config["embedder_model_id"] = embedder.model_id
        stored_config["embedding_usage"] = {
            "input_tokens": usage.input_tokens,
            "cost_usd": usage.cost_usd,
        }

    with store.transaction():
        store.create_version(version, config=stored_config, source_manifest=manifest)
        store.insert_chunks(version, chunks)
        if embedder is not None:
            store.insert_embeddings(version, embedder.model_id, embeddings)
    logger.info("built index version %s: %d chunks", version, len(chunks))
    return version
