"""Deterministic fakes shared by the query-lane tests (no network, no database)."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from typing import Any

from tipeval.config import ExperimentConfig
from tipeval.llm.fake import hashed_bow_vector
from tipeval.types import Chunk, Completion, Usage

INDEX_VERSION = "idx-test-0001"


def chunk(cid: str, text: str, heading_path: tuple[str, ...] = ()) -> Chunk:
    """Build a chunk whose source id is the part of ``cid`` before ``#``."""
    source_id, ordinal = cid.split("#")
    return Chunk(
        chunk_id=cid,
        source_id=source_id,
        ordinal=int(ordinal),
        text=text,
        heading_path=heading_path,
    )


CHUNKS: list[Chunk] = [
    chunk(
        "rehber#0000",
        "Hastanın pozisyonu en az iki saatte bir değiştirilmelidir. Yastıklar destek sağlar.",
        ("Önleme", "Pozisyon"),
    ),
    chunk("rehber#0001", "Cilt her gün kontrol edilmeli ve kuru tutulmalıdır.", ("Önleme", "Cilt")),
    chunk(
        "rehber#0002",
        "Basınç dağıtan havalı yatak bası yarası riskini azaltır.",
        ("Önleme", "Yatak"),
    ),
    chunk(
        "beslenme#0000",
        "Yeterli protein ve sıvı alımı yara iyileşmesini destekler.",
        ("Beslenme",),
    ),
]


class InMemoryStore:
    """Duck-typed ``IndexStore``: exact cosine scan over fake-embedded chunks."""

    def __init__(self, chunks: Sequence[Chunk], version: str | None = INDEX_VERSION) -> None:
        self.chunks = list(chunks)
        self.version = version
        self.vectors = [hashed_bow_vector(c.text) for c in self.chunks]
        self.dense_calls: list[tuple[str, int]] = []
        self.load_calls: list[str] = []
        self.closed = False

    def latest_version(self) -> str | None:
        return self.version

    def load_chunks(self, index_version: str) -> list[Chunk]:
        self.load_calls.append(index_version)
        return sorted(self.chunks, key=lambda c: c.chunk_id)

    def dense_search(
        self, index_version: str, query_vector: Sequence[float], k: int
    ) -> list[tuple[Chunk, float]]:
        self.dense_calls.append((index_version, k))
        scored = [
            (c, sum(a * b for a, b in zip(vec, query_vector, strict=True)))
            for c, vec in zip(self.chunks, self.vectors, strict=True)
        ]
        scored.sort(key=lambda item: -item[1])
        return scored[:k]

    def close(self) -> None:
        self.closed = True


class ScriptedChat:
    """ChatModel returning a fixed text; records every call (thread-safe)."""

    def __init__(self, text: str, *, usage: Usage | None = None) -> None:
        self.provider = "fake"
        self.model = "scripted"
        self.text = text
        self.usage = usage or Usage(100, 20, 0.002)
        self.calls: list[tuple[str, str, int]] = []
        self._lock = threading.Lock()

    def complete(self, system: str, user: str, *, max_output_tokens: int) -> Completion:
        with self._lock:
            self.calls.append((system, user, max_output_tokens))
        return Completion(
            text=self.text, provider=self.provider, model=self.model, usage=self.usage
        )


def config(mode: str, *, rerank: bool = False, top_k: int = 2) -> ExperimentConfig:
    """Return a fake-model experiment config for a retrieval mode."""
    data: dict[str, Any] = {
        "experiment_id": f"T-{mode.upper()}",
        "name": f"test-{mode}",
        "retrieval": {
            "mode": mode,
            "top_k": top_k,
            "candidate_k": 4,
            "rrf_k": 60,
            "rerank": {"enabled": rerank, "kind": "fake", "model": "fake-overlap"},
        },
        "generation": {
            "model": {
                "kind": "fake",
                "vendor": "fake-generator",
                "model": "fake-extractive",
                "input_usd_per_mtok": 1.0,
                "output_usd_per_mtok": 2.0,
            },
            "prompt": "prompts/answer_no_rag.v1.md" if mode == "none" else "prompts/answer.v1.md",
        },
    }
    if mode in ("dense", "hybrid"):
        data["index"] = {"embedding": {"kind": "fake", "model": "fake-hash-256"}}
    return ExperimentConfig.model_validate(data)
