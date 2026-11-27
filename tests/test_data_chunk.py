"""Tests for fixed and heading-based chunking (FR-3)."""

from __future__ import annotations

from itertools import pairwise

from tipeval.config import ChunkingSpec
from tipeval.ingest.chunk import MIN_SECTION_WORDS, chunk_document
from tipeval.ingest.parse import Block, ParsedDocument


def _words(prefix: str, count: int) -> str:
    return " ".join(f"{prefix}{index}" for index in range(count))


def test_fixed_windows_with_overlap_and_start_heading() -> None:
    doc = ParsedDocument(
        "kaynak",
        [Block(("Giriş",), _words("a", 6)), Block(("Giriş", "Önleme"), _words("b", 6))],
    )
    chunks = chunk_document(doc, ChunkingSpec(strategy="fixed", size_words=5, overlap_words=2))
    assert [chunk.text for chunk in chunks] == [
        "a0 a1 a2 a3 a4",
        "a3 a4 a5 b0 b1",
        "b0 b1 b2 b3 b4",
        "b3 b4 b5",
    ]
    assert [chunk.heading_path for chunk in chunks] == [
        ("Giriş",),
        ("Giriş",),
        ("Giriş", "Önleme"),
        ("Giriş", "Önleme"),
    ]
    assert [chunk.chunk_id for chunk in chunks] == [
        "kaynak#0000",
        "kaynak#0001",
        "kaynak#0002",
        "kaynak#0003",
    ]
    assert [chunk.ordinal for chunk in chunks] == [0, 1, 2, 3]
    assert all(chunk.source_id == "kaynak" for chunk in chunks)


def test_fixed_exact_fit_has_no_trailing_window() -> None:
    doc = ParsedDocument("s", [Block((), _words("w", 8))])
    chunks = chunk_document(doc, ChunkingSpec(strategy="fixed", size_words=5, overlap_words=2))
    assert [chunk.text.split()[-1] for chunk in chunks] == ["w4", "w7"]


def test_empty_document_has_no_chunks() -> None:
    for strategy in ("fixed", "heading"):
        spec = ChunkingSpec(strategy=strategy)  # type: ignore[arg-type]
        assert chunk_document(ParsedDocument("s", []), spec) == []


def test_heading_one_chunk_per_section() -> None:
    doc = ParsedDocument(
        "s",
        [
            Block(("A",), _words("a", 30)),
            Block(("A",), _words("b", 20)),  # same section, second paragraph
            Block(("A", "B"), _words("c", 45)),
        ],
    )
    chunks = chunk_document(doc, ChunkingSpec(strategy="heading", max_words=100))
    assert [(chunk.heading_path, len(chunk.text.split())) for chunk in chunks] == [
        (("A",), 50),
        (("A", "B"), 45),
    ]


def test_heading_merges_tiny_sections_into_next() -> None:
    small = MIN_SECTION_WORDS // 4
    doc = ParsedDocument(
        "s",
        [
            Block(("Bakım",), _words("p", small)),
            Block(("Bakım", "Cilt"), _words("q", small)),
            Block(("Bakım", "Cilt", "Nem"), _words("r", MIN_SECTION_WORDS)),
            Block(("Beslenme",), _words("t", 3)),  # tiny but last: kept on its own
        ],
    )
    chunks = chunk_document(doc, ChunkingSpec(strategy="heading", max_words=400))
    assert len(chunks) == 2
    merged, last = chunks
    assert merged.text.split()[:1] == ["p0"]
    assert len(merged.text.split()) == 2 * small + MIN_SECTION_WORDS
    assert merged.heading_path == ("Bakım",)  # common prefix of the merged sections
    assert last.heading_path == ("Beslenme",)
    assert last.text == "t0 t1 t2"
    assert [chunk.chunk_id for chunk in chunks] == ["s#0000", "s#0001"]


def test_heading_splits_long_sections_into_balanced_windows() -> None:
    doc = ParsedDocument("s", [Block(("Uzun",), _words("w", 250))])
    spec = ChunkingSpec(strategy="heading", max_words=100, size_words=200, overlap_words=10)
    chunks = chunk_document(doc, spec)
    sizes = [len(chunk.text.split()) for chunk in chunks]
    assert len(chunks) == 3
    assert max(sizes) <= 100
    assert max(sizes) - min(sizes) <= 10  # balanced, no tiny tail
    texts = [chunk.text.split() for chunk in chunks]
    for first, second in pairwise(texts):
        assert first[-10:] == second[:10]
    assert texts[0][0] == "w0"
    assert texts[-1][-1] == "w249"
    assert all(chunk.heading_path == ("Uzun",) for chunk in chunks)


def test_chunking_is_deterministic() -> None:
    doc = ParsedDocument("s", [Block(("A",), _words("x", 500))])
    spec = ChunkingSpec(strategy="heading", max_words=120)
    assert chunk_document(doc, spec) == chunk_document(doc, spec)
