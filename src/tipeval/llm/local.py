"""Local ``sentence-transformers`` embedder and cross-encoder reranker.

Requires the optional extra ``local-models``; the library is imported lazily on
first use so the rest of the package works without it.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

from tipeval.types import RetrievedPassage, Usage

PROVIDER = "sentence_transformers"


MISSING_EXTRA_MESSAGE = (
    "sentence-transformers is not installed; install the extra with `uv sync --extra local-models`"
)


class SentenceTransformerEmbedder:
    """Local embedding model; vectors are L2-normalised, usage is free."""

    provider = PROVIDER

    def __init__(self, model_name: str) -> None:
        """Remember the model name; weights load on first ``embed`` call."""
        self.model_id = model_name
        self.endpoint = "local"
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import SentenceTransformer
                except ImportError as exc:
                    raise ImportError(MISSING_EXTRA_MESSAGE) from exc
                self._model = SentenceTransformer(self.model_id)
            return self._model

    def embed(self, texts: Sequence[str]) -> tuple[list[list[float]], Usage]:
        """Embed texts locally."""
        if not texts:
            return [], Usage()
        model = self._load()
        array = model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        vectors = [[float(x) for x in row] for row in array]
        return vectors, Usage()


class CrossEncoderReranker:
    """Local multilingual cross-encoder reranker."""

    def __init__(self, model_name: str, *, max_length: int = 512) -> None:
        """Remember the model name and input length; weights load on first ``rerank`` call."""
        self.model_id = model_name
        self.max_length = max_length
        self._model: Any = None
        self._lock = threading.Lock()

    def _load(self) -> Any:
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import CrossEncoder
                except ImportError as exc:
                    raise ImportError(MISSING_EXTRA_MESSAGE) from exc
                self._model = CrossEncoder(self.model_id, max_length=self.max_length)
            return self._model

    def rerank(
        self, query: str, passages: Sequence[RetrievedPassage], top_n: int
    ) -> list[RetrievedPassage]:
        """Score (query, passage) pairs and return the best ``top_n``."""
        if not passages:
            return []
        model = self._load()
        scores = model.predict([(query, p.chunk.text) for p in passages], show_progress_bar=False)
        ranked = sorted(
            zip((float(s) for s in scores), passages, strict=True),
            key=lambda item: (-item[0], item[1].rank),
        )[: max(top_n, 0)]
        return [
            RetrievedPassage(
                chunk=p.chunk, score=score, rank=rank, retriever=f"{p.retriever}+rerank"
            )
            for rank, (score, p) in enumerate(ranked, start=1)
        ]
