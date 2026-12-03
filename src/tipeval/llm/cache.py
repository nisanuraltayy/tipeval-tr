"""Response cache keyed by the digest of the full model request (ADR-0003).

A second eval run with the same configuration sends no request twice, so its
cost approaches zero. The cache is one SQLite file, safe to share between the
threads of a concurrent eval run.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tipeval.llm.base import ChatModel, Embedder
from tipeval.types import Completion, Usage

_SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key TEXT PRIMARY KEY,
    response TEXT NOT NULL,
    created_at REAL NOT NULL
)
"""


def canonical_json(value: Mapping[str, Any]) -> str:
    """Serialise a request deterministically (sorted keys, no whitespace)."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class ResponseCache:
    """SQLite-backed, thread-safe key/value store for model responses."""

    def __init__(self, path: Path) -> None:
        """Open (and create if needed) the cache file.

        Args:
            path: SQLite file, e.g. ``.cache/llm.sqlite``; parent dirs are created.
        """
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.path), check_same_thread=False, isolation_level=None, timeout=30.0
        )
        with self._lock:
            if str(self.path) != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(_SCHEMA)

    @staticmethod
    def make_key(request: Mapping[str, Any]) -> str:
        """Return the sha256 hex digest of the canonical JSON of a request.

        Args:
            request: Everything that determines the response (provider, model,
                messages, max tokens, temperature, ...).

        Returns:
            A 64-character hex key.
        """
        return hashlib.sha256(canonical_json(request).encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        """Return the cached response for a key, or None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT response FROM responses WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        value: dict[str, Any] = json.loads(row[0])
        return value

    def put(self, key: str, response: Mapping[str, Any]) -> None:
        """Store (or replace) the response for a key."""
        payload = canonical_json(response)
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO responses (key, response, created_at) VALUES (?, ?, ?)",
                (key, payload, time.time()),
            )

    def __len__(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM responses").fetchone()
        return int(row[0])

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._conn.close()


def _endpoint(model: object) -> str:
    return str(getattr(model, "endpoint", ""))


class CachedChatModel:
    """Wraps a chat model; identical requests are answered from the cache.

    Cached completions keep the usage recorded on the original call and carry
    ``cached=True``, so reports can show both the nominal and the actual spend.
    """

    def __init__(self, inner: ChatModel, cache: ResponseCache) -> None:
        """Wrap ``inner`` with ``cache``."""
        self.inner = inner
        self.cache = cache
        self.provider = inner.provider
        self.model = inner.model
        self.endpoint = _endpoint(inner)

    def request_key(self, system: str, user: str, *, max_output_tokens: int) -> str:
        """Return the cache key of one chat request."""
        return ResponseCache.make_key(
            {
                "type": "chat",
                "provider": self.provider,
                "endpoint": self.endpoint,
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_output_tokens": max_output_tokens,
                # Sampling and reasoning settings are part of the request (ADR-0005).
                # Models without extra settings keep the original key.
                **(getattr(self.inner, "request_params", None) or {"temperature": 0.0}),
            }
        )

    def complete(self, system: str, user: str, *, max_output_tokens: int) -> Completion:
        """Return the cached completion or call the wrapped model and cache it."""
        key = self.request_key(system, user, max_output_tokens=max_output_tokens)
        hit = self.cache.get(key)
        if hit is not None:
            return Completion(
                text=hit["text"],
                provider=self.provider,
                model=self.model,
                usage=Usage(hit["input_tokens"], hit["output_tokens"], hit["cost_usd"]),
                cached=True,
            )
        completion = self.inner.complete(system, user, max_output_tokens=max_output_tokens)
        self.cache.put(
            key,
            {
                "text": completion.text,
                "input_tokens": completion.usage.input_tokens,
                "output_tokens": completion.usage.output_tokens,
                "cost_usd": completion.usage.cost_usd,
            },
        )
        return completion


class CachedEmbedder:
    """Wraps an embedder; identical batches are answered from the cache."""

    def __init__(self, inner: Embedder, cache: ResponseCache, *, provider: str) -> None:
        """Wrap ``inner`` with ``cache``; ``provider`` is part of the key."""
        self.inner = inner
        self.cache = cache
        self.provider = provider
        self.model_id = inner.model_id
        self.endpoint = _endpoint(inner)

    def embed(self, texts: Sequence[str]) -> tuple[list[list[float]], Usage]:
        """Return cached vectors for the batch or embed and cache them."""
        key = ResponseCache.make_key(
            {
                "type": "embedding",
                "provider": self.provider,
                "endpoint": self.endpoint,
                "model": self.model_id,
                "input": list(texts),
            }
        )
        hit = self.cache.get(key)
        if hit is not None:
            return hit["vectors"], Usage(hit["input_tokens"], 0, hit["cost_usd"])
        vectors, usage = self.inner.embed(texts)
        self.cache.put(
            key,
            {"vectors": vectors, "input_tokens": usage.input_tokens, "cost_usd": usage.cost_usd},
        )
        return vectors, usage
