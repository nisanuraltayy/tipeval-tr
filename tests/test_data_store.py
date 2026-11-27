"""SQL-level tests for IndexStore against a mocked connection (no database)."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

import pytest

from tipeval.index.store import IndexStore, vector_literal
from tipeval.types import Chunk


class _Cursor:
    def __init__(self, conn: MockConnection) -> None:
        self._conn = conn

    def __enter__(self) -> _Cursor:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def executemany(self, query: str, rows: Sequence[tuple[Any, ...]]) -> None:
        self._conn.many.append((query, list(rows)))


class _Result:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


class MockConnection:
    def __init__(self, rows: list[tuple[Any, ...]] | None = None) -> None:
        self.rows = rows or []
        self.calls: list[tuple[str, tuple[Any, ...] | None]] = []
        self.many: list[tuple[str, list[tuple[Any, ...]]]] = []
        self.in_transaction = False
        self.closed = False

    def execute(self, query: str, params: tuple[Any, ...] | None = None) -> _Result:
        self.calls.append((query, params))
        return _Result(self.rows)

    def cursor(self) -> _Cursor:
        return _Cursor(self)

    @contextmanager
    def transaction(self) -> Iterator[None]:
        self.in_transaction = True
        try:
            yield
        finally:
            self.in_transaction = False

    def close(self) -> None:
        self.closed = True


def test_vector_literal() -> None:
    assert vector_literal([0.5, -1, 2e-06]) == "[0.5,-1.0,2e-06]"
    with pytest.raises(ValueError):
        vector_literal([])
    with pytest.raises(ValueError):
        vector_literal([1.0, math.nan])


def test_latest_version() -> None:
    conn = MockConnection([("abc123",)])
    assert IndexStore.from_connection(conn).latest_version() == "abc123"
    assert "ORDER BY created_at DESC" in conn.calls[0][0]
    assert IndexStore.from_connection(MockConnection()).latest_version() is None


def test_load_chunks_orders_by_chunk_id() -> None:
    conn = MockConnection([("s#0000", "s", 0, ["Giriş", "Tanım"], "metin")])
    chunks = IndexStore.from_connection(conn).load_chunks("v1")
    assert chunks == [Chunk("s#0000", "s", 0, "metin", ("Giriş", "Tanım"))]
    query, params = conn.calls[0]
    assert "ORDER BY c.chunk_id" in query
    assert params == ("v1",)


def test_dense_search_uses_cosine_distance() -> None:
    conn = MockConnection([("s#0001", "s", 1, [], "metin", 0.25)])
    results = IndexStore.from_connection(conn).dense_search("v1", [0.1, 0.2], 3)
    assert results == [(Chunk("s#0001", "s", 1, "metin", ()), 0.75)]
    query, params = conn.calls[0]
    assert "e.embedding <=> %s::vector" in query
    assert "ORDER BY distance, c.chunk_id LIMIT %s" in query
    assert params == ("[0.1,0.2]", "v1", 3)
    assert IndexStore.from_connection(MockConnection()).dense_search("v1", [1.0], 0) == []


def test_writes() -> None:
    conn = MockConnection()
    store = IndexStore.from_connection(conn)
    chunk = Chunk("s#0000", "s", 0, "metin", ("Giriş",))
    with store.transaction():
        assert conn.in_transaction
        store.create_version("v1", config={"a": 1}, source_manifest=[{"id": "s"}])
        store.insert_chunks("v1", [chunk])
        store.insert_embeddings("v1", "fake-model", [("s#0000", [1.0, 0.0])])
    assert conn.calls[0][0].startswith("INSERT INTO index_versions")
    assert conn.many[0][1] == [("v1", "s#0000", "s", 0, ["Giriş"], "metin")]
    assert "%s::vector" in conn.many[1][0]
    assert conn.many[1][1] == [("v1", "s#0000", "fake-model", "[1.0,0.0]")]
    store.insert_chunks("v1", [])
    store.insert_embeddings("v1", "m", [])
    assert len(conn.many) == 2
    store.close()
    assert conn.closed


def test_list_versions_and_has_version() -> None:
    created = datetime(2026, 11, 27, tzinfo=UTC)
    conn = MockConnection([("v1", created, {"parser_version": "1"}, 10, 10)])
    store = IndexStore.from_connection(conn)
    [info] = store.list_versions()
    assert (info.version, info.created_at, info.chunk_count, info.embedding_count) == (
        "v1",
        created,
        10,
        10,
    )
    assert info.config == {"parser_version": "1"}
    assert store.has_version("v1")
    assert not IndexStore.from_connection(MockConnection()).has_version("v1")
