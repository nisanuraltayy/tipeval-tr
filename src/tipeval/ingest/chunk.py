"""Split parsed documents into retrievable chunks (FR-3).

Two strategies, both measured in whitespace-separated words:

* ``fixed``: sliding windows of ``size_words`` with ``overlap_words`` overlap
  over the whole document; a chunk carries the heading path of its first word.
* ``heading``: one chunk per heading section; sections longer than
  ``max_words`` are split into balanced overlapping windows, and sections
  shorter than ``MIN_SECTION_WORDS`` are merged into the following section.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from tipeval.config import ChunkingSpec
from tipeval.ingest.parse import ParsedDocument
from tipeval.types import Chunk

MIN_SECTION_WORDS = 40

_Path = tuple[str, ...]


def chunk_id(source_id: str, ordinal: int) -> str:
    """Return the stable chunk id ``"<source_id>#<ordinal:04d>"``."""
    return f"{source_id}#{ordinal:04d}"


def _windows(length: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Return ``[start, end)`` word windows of ``size`` with ``overlap`` covering ``length``."""
    step = size - overlap
    spans: list[tuple[int, int]] = []
    start = 0
    while True:
        end = min(start + size, length)
        spans.append((start, end))
        if end >= length:
            return spans
        start += step


def _balanced_windows(length: int, max_size: int, overlap: int) -> list[tuple[int, int]]:
    """Split ``length`` words into the fewest equal-sized windows of at most ``max_size``."""
    if length <= max_size:
        return [(0, length)]
    overlap = min(overlap, max_size - 1)
    count = math.ceil((length - overlap) / (max_size - overlap))
    size = math.ceil((length + (count - 1) * overlap) / count)
    return _windows(length, size, overlap)


def _common_prefix(first: _Path, second: _Path) -> _Path:
    prefix: list[str] = []
    for left, right in zip(first, second, strict=False):
        if left != right:
            break
        prefix.append(left)
    return tuple(prefix)


def _fixed(doc: ParsedDocument, spec: ChunkingSpec) -> list[tuple[_Path, list[str]]]:
    words: list[str] = []
    paths: list[_Path] = []
    for block in doc.blocks:
        block_words = block.text.split()
        words.extend(block_words)
        paths.extend([block.heading_path] * len(block_words))
    if not words:
        return []
    return [
        (paths[start], words[start:end])
        for start, end in _windows(len(words), spec.size_words, spec.overlap_words)
    ]


def _sections(doc: ParsedDocument) -> list[tuple[_Path, list[str]]]:
    """Group consecutive blocks that share a heading path."""
    sections: list[tuple[_Path, list[str]]] = []
    for block in doc.blocks:
        block_words = block.text.split()
        if not block_words:
            continue
        if sections and sections[-1][0] == block.heading_path:
            sections[-1][1].extend(block_words)
        else:
            sections.append((block.heading_path, block_words))
    return sections


def _heading(doc: ParsedDocument, spec: ChunkingSpec) -> list[tuple[_Path, list[str]]]:
    pieces: list[tuple[_Path, list[str]]] = []
    sections = _sections(doc)
    pending: list[str] = []
    pending_path: _Path = ()
    for position, (path, words) in enumerate(sections):
        if pending:
            words = pending + words
            path = _common_prefix(pending_path, path)
        is_last = position == len(sections) - 1
        if len(words) < MIN_SECTION_WORDS and not is_last:
            pending, pending_path = words, path
            continue
        pending = []
        for start, end in _balanced_windows(len(words), spec.max_words, spec.overlap_words):
            pieces.append((path, words[start:end]))
    return pieces


def chunk_document(doc: ParsedDocument, spec: ChunkingSpec) -> list[Chunk]:
    """Split one parsed document into chunks.

    Args:
        doc: Parsed source document.
        spec: Chunking strategy and sizes.

    Returns:
        Chunks in reading order with ordinals from 0 and ids ``<source_id>#<ordinal:04d>``.
    """
    pieces = _fixed(doc, spec) if spec.strategy == "fixed" else _heading(doc, spec)
    return [
        Chunk(
            chunk_id=chunk_id(doc.source_id, ordinal),
            source_id=doc.source_id,
            ordinal=ordinal,
            text=" ".join(words),
            heading_path=path,
        )
        for ordinal, (path, words) in enumerate(pieces)
    ]


def chunk_documents(docs: Sequence[ParsedDocument], spec: ChunkingSpec) -> list[Chunk]:
    """Chunk several documents, preserving document order."""
    return [chunk for doc in docs for chunk in chunk_document(doc, spec)]
