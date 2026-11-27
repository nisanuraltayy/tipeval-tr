"""Provider-neutral model interfaces (FR-10).

Every chat and embedding backend implements one of these protocols, so the
query pipeline and the judge never import a vendor SDK directly.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from tipeval.types import Completion, RetrievedPassage, Usage


class ChatModel(Protocol):
    """A chat model called at temperature 0 (ADR-0002)."""

    provider: str
    model: str

    def complete(self, system: str, user: str, *, max_output_tokens: int) -> Completion:
        """Return one completion for a system + user message pair."""
        ...


class Embedder(Protocol):
    """A text embedding model."""

    model_id: str

    def embed(self, texts: Sequence[str]) -> tuple[list[list[float]], Usage]:
        """Embed texts in order; returns vectors and the usage they cost."""
        ...


class Reranker(Protocol):
    """A cross-encoder that re-scores retrieved passages for one query."""

    model_id: str

    def rerank(
        self, query: str, passages: Sequence[RetrievedPassage], top_n: int
    ) -> list[RetrievedPassage]:
        """Return the best ``top_n`` passages, re-ranked from 1."""
        ...
