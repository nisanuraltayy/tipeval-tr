"""Okapi BM25 (FR-6)."""

from __future__ import annotations

import math

import pytest

from tipeval.retrieval.bm25 import BM25Index
from tipeval.retrieval.text import analyze
from tipeval.types import Chunk


def _chunk(cid: str, text: str) -> Chunk:
    return Chunk(chunk_id=cid, source_id=cid.split("#")[0], ordinal=0, text=text)


CHUNKS = [
    _chunk("a#0000", "Hastanın pozisyonu iki saatte bir değiştirilmelidir."),
    _chunk("a#0001", "Cilt her gün kontrol edilmeli ve kuru tutulmalıdır."),
    _chunk("b#0000", "Pozisyon değişikliği basıncı azaltır. Pozisyon verme yastıkla desteklenir."),
    _chunk("b#0001", "Yeterli protein ve sıvı alımı yara iyileşmesini destekler."),
]


def _expected_score(index: BM25Index, query: str, doc: Chunk, docs: list[Chunk]) -> float:
    k1, b = 1.5, 0.75
    lengths = [len(analyze(d.text)) for d in docs]
    avgdl = sum(lengths) / len(lengths)
    terms = analyze(doc.text)
    score = 0.0
    for term in set(analyze(query)):
        tf = terms.count(term)
        if tf == 0:
            continue
        df = sum(1 for d in docs if term in analyze(d.text))
        idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        assert index.idf(term) == pytest.approx(idf)
        score += (
            analyze(query).count(term)
            * idf
            * tf
            * (k1 + 1)
            / (tf + k1 * (1 - b + b * len(terms) / avgdl))
        )
    return score


def test_scores_match_okapi_formula() -> None:
    index = BM25Index(CHUNKS)
    query = "pozisyon ne sıklıkla değiştirilmeli"
    scores = index.scores(query)
    for doc_id, chunk in enumerate(CHUNKS):
        expected = _expected_score(index, query, chunk, CHUNKS)
        if expected > 0:
            assert scores[doc_id] == pytest.approx(expected)
        else:
            assert doc_id not in scores


def test_search_ranks_from_one_with_label() -> None:
    results = BM25Index(CHUNKS).search("Pozisyon değişikliği", k=3)
    assert [p.rank for p in results] == list(range(1, len(results) + 1))
    assert all(p.retriever == "bm25" for p in results)
    assert results[0].chunk.chunk_id == "b#0000"
    assert [p.score for p in results] == sorted((p.score for p in results), reverse=True)


def test_search_matches_inflected_query() -> None:
    results = BM25Index(CHUNKS).search("yaraların iyileşmesi", k=1)
    assert results[0].chunk.chunk_id == "b#0001"


def test_search_respects_k_and_skips_non_matching() -> None:
    index = BM25Index(CHUNKS)
    assert len(index.search("pozisyon", k=1)) == 1
    assert index.search("uçak bileti", k=5) == []
    assert index.search("pozisyon", k=0) == []


def test_ties_break_by_chunk_order() -> None:
    docs = [_chunk("x#0001", "yara bakımı"), _chunk("x#0000", "yara bakımı")]
    results = BM25Index(docs).search("yara", k=2)
    assert [p.chunk.chunk_id for p in results] == ["x#0001", "x#0000"]
    assert results[0].score == results[1].score


def test_empty_index() -> None:
    index = BM25Index([])
    assert len(index) == 0
    assert index.search("yara", k=3) == []


def test_parameters_change_scores() -> None:
    default = BM25Index(CHUNKS).scores("pozisyon")
    no_length_norm = BM25Index(CHUNKS, b=0.0).scores("pozisyon")
    assert default != no_length_norm
