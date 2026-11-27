"""Hybrid retrieval: reciprocal rank fusion of BM25 and dense, optional rerank (FR-7)."""

from __future__ import annotations

from collections.abc import Sequence

from tipeval.llm.base import Reranker
from tipeval.retrieval.bm25 import BM25Index
from tipeval.retrieval.dense import DenseStore, dense_search
from tipeval.types import Chunk, RetrievedPassage

RETRIEVER_NAME = "hybrid"


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievedPassage]],
    *,
    rrf_k: int,
    limit: int,
    retriever: str = RETRIEVER_NAME,
) -> list[RetrievedPassage]:
    """Fuse several rankings with RRF: ``score(d) = sum 1 / (rrf_k + rank_i(d))``.

    Ties break by the best single rank, then by chunk id, so the result is
    deterministic.

    Args:
        rankings: Rankings to fuse, each ranked from 1.
        rrf_k: RRF smoothing constant (60 in the original paper).
        limit: Maximum number of fused passages.
        retriever: Label of the fused passages.

    Returns:
        Fused passages ranked from 1.
    """
    fused: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        for passage in ranking:
            cid = passage.chunk.chunk_id
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + passage.rank)
            best_rank[cid] = min(best_rank.get(cid, passage.rank), passage.rank)
            chunks.setdefault(cid, passage.chunk)
    ordered = sorted(fused, key=lambda cid: (-fused[cid], best_rank[cid], cid))[: max(limit, 0)]
    return [
        RetrievedPassage(chunk=chunks[cid], score=fused[cid], rank=rank, retriever=retriever)
        for rank, cid in enumerate(ordered, start=1)
    ]


def rerank(
    reranker: Reranker, query: str, passages: Sequence[RetrievedPassage], top_k: int
) -> list[RetrievedPassage]:
    """Re-score candidates with a cross-encoder and keep the best ``top_k``.

    Args:
        reranker: The reranker.
        query: Raw question text.
        passages: Candidates from a first-stage retriever.
        top_k: Number of passages to keep.

    Returns:
        Passages ranked from 1 by the reranker.
    """
    if not passages:
        return []
    return reranker.rerank(query, passages, top_k)


def hybrid_search(
    query: str,
    query_vector: Sequence[float],
    *,
    bm25: BM25Index,
    store: DenseStore,
    index_version: str,
    candidate_k: int,
    rrf_k: int,
    top_k: int,
    reranker: Reranker | None = None,
) -> list[RetrievedPassage]:
    """BM25 + dense candidates fused with RRF, optionally reranked.

    Each retriever contributes ``candidate_k`` candidates. Without a reranker the
    fused list is cut to ``top_k``; with one, all fused candidates (up to
    ``candidate_k``) are reranked and the best ``top_k`` kept.

    Args:
        query: Raw question text.
        query_vector: Embedded question (same model as the index).
        bm25: BM25 index over the same index version.
        store: Index store for dense search.
        index_version: Index version to search.
        candidate_k: Candidates per retriever.
        rrf_k: RRF smoothing constant.
        top_k: Final number of passages.
        reranker: Optional cross-encoder.

    Returns:
        Passages ranked from 1 (``retriever="hybrid"`` or the reranker's label).
    """
    sparse = bm25.search(query, candidate_k)
    dense = dense_search(store, index_version, query_vector, candidate_k)
    if reranker is None:
        return reciprocal_rank_fusion([sparse, dense], rrf_k=rrf_k, limit=top_k)
    fused = reciprocal_rank_fusion([sparse, dense], rrf_k=rrf_k, limit=candidate_k)
    return rerank(reranker, query, fused, top_k)
