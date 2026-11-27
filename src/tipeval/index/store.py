"""Postgres + pgvector storage for index versions, chunks and embeddings (FR-4).

Embeddings live in an untyped ``vector`` column so several embedding models
(and dimensions) coexist across index versions. Dense search is an exact
cosine scan with the ``<=>`` operator; vectors travel as text literals
(``'[0.1,0.2]'::vector``) so no pgvector client package is needed.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from psycopg.types.json import Jsonb

from tipeval.db import connect
from tipeval.types import Chunk

_CHUNK_COLUMNS = "c.chunk_id, c.source_id, c.ordinal, c.heading_path, c.text"


@dataclass(frozen=True, slots=True)
class IndexVersionInfo:
    """Summary row for ``tipeval index list``."""

    version: str
    created_at: datetime
    config: dict[str, Any]
    chunk_count: int
    embedding_count: int


def vector_literal(vector: Sequence[float]) -> str:
    """Format a vector as a pgvector text literal, e.g. ``[0.1,0.2]``.

    Raises:
        ValueError: The vector is empty or holds NaN/infinite values.
    """
    if not vector:
        raise ValueError("cannot store an empty vector")
    values = [float(value) for value in vector]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("vector contains NaN or infinite values")
    return "[" + ",".join(repr(value) for value in values) + "]"


def _row_to_chunk(row: Sequence[Any]) -> Chunk:
    chunk_id, source_id, ordinal, heading_path, text = row[:5]
    return Chunk(
        chunk_id=chunk_id,
        source_id=source_id,
        ordinal=int(ordinal),
        text=text,
        heading_path=tuple(heading_path or ()),
    )


class IndexStore:
    """Read/write access to the index tables created by ``migrations/0001_init.sql``."""

    def __init__(self, dsn: str) -> None:
        """Connect to Postgres.

        Args:
            dsn: Connection string, normally ``$DATABASE_URL``. Server-side
                prepared statements are disabled so transaction-mode poolers
                (Supabase pgbouncer/supavisor) work.
        """
        self._conn: Any = connect(dsn)

    @classmethod
    def from_connection(cls, conn: Any) -> IndexStore:
        """Wrap an existing autocommit connection (or a test double)."""
        store = cls.__new__(cls)
        store._conn = conn
        return store

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Group writes so a failed build leaves no partial index version."""
        with self._conn.transaction():
            yield

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    # ------------------------------------------------------------------ reads

    def latest_version(self) -> str | None:
        """Return the most recently created index version, or None when there is none."""
        row = self._conn.execute(
            "SELECT version FROM index_versions ORDER BY created_at DESC, version DESC LIMIT 1"
        ).fetchone()
        return None if row is None else str(row[0])

    def has_version(self, index_version: str) -> bool:
        """Return True when ``index_version`` was already built."""
        row = self._conn.execute(
            "SELECT 1 FROM index_versions WHERE version = %s", (index_version,)
        ).fetchone()
        return row is not None

    def load_chunks(self, index_version: str) -> list[Chunk]:
        """Return every chunk of an index version, ordered by chunk id."""
        rows = self._conn.execute(
            f"SELECT {_CHUNK_COLUMNS} FROM chunks c WHERE c.index_version = %s ORDER BY c.chunk_id",
            (index_version,),
        ).fetchall()
        return [_row_to_chunk(row) for row in rows]

    def dense_search(
        self, index_version: str, query_vector: Sequence[float], k: int
    ) -> list[tuple[Chunk, float]]:
        """Exact cosine-similarity search over one index version.

        Args:
            index_version: Version to search.
            query_vector: Query embedding from the same model as the index.
            k: Number of results.

        Returns:
            ``(chunk, cosine similarity)`` pairs, best first (ties by chunk id).
        """
        if k <= 0:
            return []
        literal = vector_literal(query_vector)
        rows = self._conn.execute(
            f"SELECT {_CHUNK_COLUMNS}, e.embedding <=> %s::vector AS distance "
            "FROM chunk_embeddings e "
            "JOIN chunks c ON c.index_version = e.index_version AND c.chunk_id = e.chunk_id "
            "WHERE e.index_version = %s "
            "ORDER BY distance, c.chunk_id LIMIT %s",
            (literal, index_version, k),
        ).fetchall()
        return [(_row_to_chunk(row), 1.0 - float(row[5])) for row in rows]

    def list_versions(self) -> list[IndexVersionInfo]:
        """Return all index versions, newest first, with chunk and embedding counts."""
        rows = self._conn.execute(
            "SELECT v.version, v.created_at, v.config, "
            "(SELECT count(*) FROM chunks c WHERE c.index_version = v.version), "
            "(SELECT count(*) FROM chunk_embeddings e WHERE e.index_version = v.version) "
            "FROM index_versions v ORDER BY v.created_at DESC, v.version DESC"
        ).fetchall()
        return [
            IndexVersionInfo(
                version=str(row[0]),
                created_at=row[1],
                config=dict(row[2] or {}),
                chunk_count=int(row[3]),
                embedding_count=int(row[4]),
            )
            for row in rows
        ]

    # ------------------------------------------------------------------ writes

    def create_version(
        self,
        index_version: str,
        *,
        config: dict[str, Any],
        source_manifest: Sequence[dict[str, str]],
    ) -> None:
        """Register an index version with its config and source manifest."""
        self._conn.execute(
            "INSERT INTO index_versions (version, config, source_manifest) VALUES (%s, %s, %s)",
            (index_version, Jsonb(config), Jsonb(list(source_manifest))),
        )

    def insert_chunks(self, index_version: str, chunks: Sequence[Chunk]) -> None:
        """Insert the chunks of an index version."""
        if not chunks:
            return
        with self._conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO chunks "
                "(index_version, chunk_id, source_id, ordinal, heading_path, text) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                [
                    (
                        index_version,
                        chunk.chunk_id,
                        chunk.source_id,
                        chunk.ordinal,
                        list(chunk.heading_path),
                        chunk.text,
                    )
                    for chunk in chunks
                ],
            )

    def insert_embeddings(
        self,
        index_version: str,
        model: str,
        embeddings: Sequence[tuple[str, Sequence[float]]],
    ) -> None:
        """Insert ``(chunk_id, vector)`` pairs produced by ``model``."""
        if not embeddings:
            return
        with self._conn.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO chunk_embeddings (index_version, chunk_id, model, embedding) "
                "VALUES (%s, %s, %s, %s::vector)",
                [
                    (index_version, chunk_id, model, vector_literal(vector))
                    for chunk_id, vector in embeddings
                ],
            )
