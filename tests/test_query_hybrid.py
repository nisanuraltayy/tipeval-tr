"""Dense search wrapper, reciprocal rank fusion, rerank (FR-5, FR-7)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pytest

from tipeval.config import EmbeddingSpec, RerankSpec
from tipeval.llm.fake import FakeEmbedder, FakeReranker, hashed_bow_vector, overlap_score
from tipeval.retrieval.bm25 import BM25Index
from tipeval.retrieval.dense import dense_search, embed_query
from tipeval.retrieval.hybrid import hybrid_search, reciprocal_rank_fusion, rerank
from tipeval.types import Chunk, RetrievedPassage


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(chunk_id=cid, source_id=cid.split("#")[0], ordinal=0, text=text)


def _passages(ids: Sequence[str], retriever: str) -> list[RetrievedPassage]:
    return [
        RetrievedPassage(chunk=_chunk(cid, cid), score=1.0 / rank, rank=rank, retriever=retriever)
        for rank, cid in enumerate(ids, start=1)
    ]


CHUNKS = [
    _chunk("a#0000", "Hastanın pozisyonu iki saatte bir değiştirilmelidir."),
    _chunk("a#0001", "Cilt her gün kontrol edilmeli ve kuru tutulmalıdır."),
    _chunk("b#0000", "Basınç dağıtan havalı yatak bası yarası riskini azaltır."),
    _chunk("b#0001", "Yeterli protein ve sıvı alımı yara iyileşmesini destekler."),
]


class VectorStore:
    """Exact cosine scan over fake-embedded chunks."""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        self.vectors = [hashed_bow_vector(c.text) for c in chunks]
        self.calls: list[tuple[str, int]] = []

    def dense_search(
        self, index_version: str, query_vector: Sequence[float], k: int
    ) -> list[tuple[Chunk, float]]:
        self.calls.append((index_version, k))
        scored = [
            (chunk, sum(a * b for a, b in zip(vec, query_vector, strict=True)))
            for chunk, vec in zip(self.chunks, self.vectors, strict=True)
        ]
        scored.sort(key=lambda item: -item[1])
        return scored[:k]


def test_rrf_scores_and_order() -> None:
    a = _passages(["x", "y", "z"], "bm25")
    b = _passages(["y", "w"], "dense")
    fused = reciprocal_rank_fusion([a, b], rrf_k=60, limit=10)
    assert [p.chunk.chunk_id for p in fused] == ["y", "x", "w", "z"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)
    assert [p.rank for p in fused] == [1, 2, 3, 4]
    assert all(p.retriever == "hybrid" for p in fused)


def test_rrf_limit_and_tie_break() -> None:
    a = _passages(["p", "q"], "bm25")
    b = _passages(["q", "p"], "dense")
    fused = reciprocal_rank_fusion([a, b], rrf_k=60, limit=1)
    assert len(fused) == 1
    assert fused[0].chunk.chunk_id == "p"  # equal score, equal best rank -> chunk id


def test_rrf_empty() -> None:
    assert reciprocal_rank_fusion([[], []], rrf_k=60, limit=5) == []


def test_fake_embedder_unit_vectors_and_similarity() -> None:
    embedder = FakeEmbedder(EmbeddingSpec(kind="fake"))
    vectors, usage = embedder.embed(["yara bakımı", "Yaraların bakımı", "uçak bileti"])
    assert len(vectors[0]) == 256
    assert math.isclose(sum(x * x for x in vectors[0]), 1.0)
    same = sum(a * b for a, b in zip(vectors[0], vectors[1], strict=True))
    other = sum(a * b for a, b in zip(vectors[0], vectors[2], strict=True))
    assert same > other
    assert usage.input_tokens > 0
    assert embedder.embed(["yara bakımı"])[0][0] == vectors[0]


def test_dense_search_wrapper() -> None:
    store = VectorStore(CHUNKS)
    vector, _ = embed_query(FakeEmbedder(EmbeddingSpec(kind="fake")), "havalı yatak")
    results = dense_search(store, "v1", vector, 2)
    assert store.calls == [("v1", 2)]
    assert results[0].chunk.chunk_id == "b#0000"
    assert [p.rank for p in results] == [1, 2]
    assert all(p.retriever == "dense" for p in results)
    assert dense_search(store, "v1", vector, 0) == []


def test_hybrid_without_reranker_returns_top_k() -> None:
    store = VectorStore(CHUNKS)
    query = "pozisyon kaç saatte bir değiştirilmeli"
    vector, _ = embed_query(FakeEmbedder(EmbeddingSpec(kind="fake")), query)
    results = hybrid_search(
        query,
        vector,
        bm25=BM25Index(CHUNKS),
        store=store,
        index_version="v1",
        candidate_k=4,
        rrf_k=60,
        top_k=2,
    )
    assert len(results) == 2
    assert results[0].chunk.chunk_id == "a#0000"
    assert all(p.retriever == "hybrid" for p in results)
    assert store.calls == [("v1", 4)]


def test_hybrid_with_reranker_reranks_candidates() -> None:
    store = VectorStore(CHUNKS)
    query = "protein ve sıvı alımı"
    vector, _ = embed_query(FakeEmbedder(EmbeddingSpec(kind="fake")), query)
    results = hybrid_search(
        query,
        vector,
        bm25=BM25Index(CHUNKS),
        store=store,
        index_version="v1",
        candidate_k=4,
        rrf_k=60,
        top_k=1,
        reranker=FakeReranker(RerankSpec(kind="fake")),
    )
    assert [p.chunk.chunk_id for p in results] == ["b#0001"]
    assert results[0].rank == 1
    assert results[0].retriever == "hybrid+rerank"
    assert results[0].score == pytest.approx(1.0)


def test_fake_reranker_orders_by_overlap_and_keeps_ties_stable() -> None:
    candidates = [
        RetrievedPassage(chunk=CHUNKS[1], score=0.9, rank=1, retriever="bm25"),
        RetrievedPassage(chunk=CHUNKS[0], score=0.8, rank=2, retriever="bm25"),
        RetrievedPassage(chunk=CHUNKS[2], score=0.7, rank=3, retriever="bm25"),
    ]
    reranker = FakeReranker(RerankSpec(kind="fake", model="fake-overlap"))
    out = reranker.rerank("hastanın pozisyonu", candidates, 3)
    assert out[0].chunk.chunk_id == "a#0000"
    assert [p.chunk.chunk_id for p in out[1:]] == ["a#0001", "b#0000"]  # both 0 -> stable
    assert [p.rank for p in out] == [1, 2, 3]
    assert reranker.model_id == "fake-overlap"


def test_rerank_helper_on_empty_candidates() -> None:
    assert rerank(FakeReranker(RerankSpec(kind="fake")), "yara", [], 3) == []


def test_overlap_score_bounds() -> None:
    assert overlap_score("", "yara") == 0.0
    assert overlap_score("yara bakımı", "yara bakımı") == 1.0
