"""Dense (embedding) retrieval through the index store (FR-5)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from tipeval.llm.base import Embedder
from tipeval.types import Chunk, RetrievedPassage, Usage

RETRIEVER_NAME = "dense"


class DenseStore(Protocol):
    """The part of ``tipeval.index.store.IndexStore`` dense retrieval needs."""

    def dense_search(
        self, index_version: str, query_vector: Sequence[float], k: int
    ) -> list[tuple[Chunk, float]]:
        """Return ``(chunk, cosine similarity)`` pairs, best first."""
        ...


def embed_query(embedder: Embedder, query: str) -> tuple[list[float], Usage]:
    """Embed one query.

    Args:
        embedder: The embedding model the index was built with.
        query: Raw question text.

    Returns:
        The query vector and the usage it cost.
    """
    vectors, usage = embedder.embed([query])
    return vectors[0], usage


def dense_search(
    store: DenseStore, index_version: str, query_vector: Sequence[float], k: int
) -> list[RetrievedPassage]:
    """Return the ``k`` chunks closest to the query vector.

    Args:
        store: Index store (exact cosine scan).
        index_version: Index version to search.
        query_vector: Embedded query (same model as the index).
        k: Maximum number of passages.

    Returns:
        Passages ranked from 1 with ``retriever="dense"``.
    """
    if k <= 0:
        return []
    hits = store.dense_search(index_version, query_vector, k)
    return [
        RetrievedPassage(chunk=chunk, score=float(score), rank=rank, retriever=RETRIEVER_NAME)
        for rank, (chunk, score) in enumerate(hits[:k], start=1)
    ]
