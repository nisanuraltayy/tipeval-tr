"""LLM response cache (ADR-0003)."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from query_fakes import ScriptedChat

from tipeval.config import EmbeddingSpec
from tipeval.llm.cache import CachedChatModel, CachedEmbedder, ResponseCache, canonical_json
from tipeval.llm.fake import FakeEmbedder
from tipeval.types import Usage


@pytest.fixture
def cache(tmp_path: Path) -> Iterator[ResponseCache]:
    store = ResponseCache(tmp_path / "nested" / "llm.sqlite")
    yield store
    store.close()


def test_key_is_order_independent_sha256() -> None:
    a = ResponseCache.make_key({"model": "m", "messages": ["ş"], "max": 5})
    b = ResponseCache.make_key({"max": 5, "messages": ["ş"], "model": "m"})
    assert a == b
    assert len(a) == 64
    assert a != ResponseCache.make_key({"model": "m", "messages": ["s"], "max": 5})
    assert canonical_json({"b": 1, "a": "ı"}) == '{"a":"ı","b":1}'


def test_get_put_and_persistence(tmp_path: Path) -> None:
    path = tmp_path / "llm.sqlite"
    first = ResponseCache(path)
    assert first.get("k") is None
    first.put("k", {"text": "yanıt", "n": 1})
    first.put("k", {"text": "yeni", "n": 2})
    assert first.get("k") == {"text": "yeni", "n": 2}
    assert len(first) == 1
    first.close()
    reopened = ResponseCache(path)
    assert reopened.get("k") == {"text": "yeni", "n": 2}
    reopened.close()


def test_chat_hit_returns_cached_true_and_original_usage(cache: ResponseCache) -> None:
    inner = ScriptedChat("Cevap [1].", usage=Usage(120, 30, 0.0042))
    model = CachedChatModel(inner, cache)
    miss = model.complete("sys", "user", max_output_tokens=64)
    hit = model.complete("sys", "user", max_output_tokens=64)
    assert len(inner.calls) == 1
    assert miss.cached is False
    assert hit.cached is True
    assert hit.text == miss.text
    assert hit.usage == Usage(120, 30, 0.0042)
    assert (hit.provider, hit.model) == (inner.provider, inner.model)


def test_chat_key_covers_every_request_field(cache: ResponseCache) -> None:
    inner = ScriptedChat("x")
    model = CachedChatModel(inner, cache)
    model.complete("sys", "user", max_output_tokens=64)
    model.complete("sys2", "user", max_output_tokens=64)
    model.complete("sys", "user2", max_output_tokens=64)
    model.complete("sys", "user", max_output_tokens=65)
    assert len(inner.calls) == 4
    other = ScriptedChat("x")
    other.model = "another-model"
    CachedChatModel(other, cache).complete("sys", "user", max_output_tokens=64)
    assert len(other.calls) == 1


def test_embedder_hit_keeps_vectors_and_usage(cache: ResponseCache) -> None:
    inner = FakeEmbedder(EmbeddingSpec(kind="fake", model="fake-hash-256"))
    calls: list[int] = []
    original = inner.embed

    def counting(texts: list[str]) -> tuple[list[list[float]], Usage]:
        calls.append(len(texts))
        return original(texts)

    inner.embed = counting  # type: ignore[method-assign]
    model = CachedEmbedder(inner, cache, provider="fake")
    first = model.embed(["yara bakımı", "pozisyon"])
    second = model.embed(["yara bakımı", "pozisyon"])
    assert calls == [2]
    assert second == first
    model.embed(["pozisyon", "yara bakımı"])
    assert calls == [2, 2]


def test_concurrent_writes_and_reads(cache: ResponseCache) -> None:
    barrier = threading.Barrier(8)

    def worker(n: int) -> None:
        barrier.wait()
        for i in range(50):
            key = f"{n}-{i}"
            cache.put(key, {"value": i, "worker": n})
            assert cache.get(key) == {"value": i, "worker": n}

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(worker, range(8)))
    assert len(cache) == 400


def test_concurrent_identical_requests_share_one_entry(cache: ResponseCache) -> None:
    inner = ScriptedChat("Aynı cevap.", usage=Usage(5, 2, 0.001))
    model = CachedChatModel(inner, cache)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: model.complete("s", "u", max_output_tokens=8), range(32)))
    assert {r.text for r in results} == {"Aynı cevap."}
    assert {r.usage for r in results} == {Usage(5, 2, 0.001)}
    assert len(cache) == 1
    assert 1 <= len(inner.calls) <= 32
