"""Exact Okapi BM25 over chunks, with Turkish stemming (FR-6).

The index lives in memory and is built once per pipeline from the chunks of one
index version. Scoring is exhaustive over the posting lists of the query terms,
so results are exact and deterministic (ties break by chunk order).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from tipeval.retrieval.text import analyze
from tipeval.types import Chunk, RetrievedPassage

RETRIEVER_NAME = "bm25"


class BM25Index:
    """Okapi BM25 index (``k1=1.5``, ``b=0.75`` by default).

    IDF uses the non-negative form ``ln(1 + (N - df + 0.5) / (df + 0.5))``.
    """

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        """Index the chunks.

        Args:
            chunks: Chunks of one index version; their order breaks score ties.
            k1: Term-frequency saturation.
            b: Length normalisation strength.
        """
        self.k1 = k1
        self.b = b
        self._chunks: list[Chunk] = list(chunks)
        self._doc_len: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = {}
        for doc_id, chunk in enumerate(self._chunks):
            terms = analyze(chunk.text)
            self._doc_len.append(len(terms))
            for term, tf in Counter(terms).items():
                self._postings.setdefault(term, []).append((doc_id, tf))
        n_docs = len(self._chunks)
        self._avgdl = (sum(self._doc_len) / n_docs) if n_docs else 0.0
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - len(post) + 0.5) / (len(post) + 0.5))
            for term, post in self._postings.items()
        }

    def __len__(self) -> int:
        return len(self._chunks)

    def idf(self, term: str) -> float:
        """Return the IDF of an analysed term (0.0 when unseen)."""
        return self._idf.get(term, 0.0)

    def scores(self, query: str) -> dict[int, float]:
        """Return BM25 scores of every chunk that shares a term with the query.

        Args:
            query: Raw query text; analysed with the same chain as the chunks.

        Returns:
            Mapping of chunk position to score (only positive scores).
        """
        scores: dict[int, float] = {}
        if not self._chunks or self._avgdl == 0.0:
            return scores
        for term, qtf in Counter(analyze(query)).items():
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf[term]
            for doc_id, tf in postings:
                norm = self.k1 * (1.0 - self.b + self.b * self._doc_len[doc_id] / self._avgdl)
                term_score = idf * tf * (self.k1 + 1.0) / (tf + norm)
                scores[doc_id] = scores.get(doc_id, 0.0) + qtf * term_score
        return {doc_id: s for doc_id, s in scores.items() if s > 0.0}

    def search(self, query: str, k: int) -> list[RetrievedPassage]:
        """Return the top ``k`` chunks for the query.

        Args:
            query: Raw query text.
            k: Maximum number of passages.

        Returns:
            Passages ranked from 1 with ``retriever="bm25"``; chunks without any
            query term are not returned.
        """
        if k <= 0:
            return []
        ranked = sorted(self.scores(query).items(), key=lambda item: (-item[1], item[0]))[:k]
        return [
            RetrievedPassage(
                chunk=self._chunks[doc_id], score=score, rank=rank, retriever=RETRIEVER_NAME
            )
            for rank, (doc_id, score) in enumerate(ranked, start=1)
        ]
