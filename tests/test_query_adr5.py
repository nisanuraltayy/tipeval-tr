"""ADR-0005 adapter settings: reasoning effort, temperature flag, free-tier pacing, max_length."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from tipeval.config import ChatModelSpec, EmbeddingSpec, RerankSpec
from tipeval.llm.cache import CachedChatModel, ResponseCache
from tipeval.llm.factory import make_reranker
from tipeval.llm.fake import FakeChatModel
from tipeval.llm.local import CrossEncoderReranker
from tipeval.llm.openai_compat import OpenAICompatibleChatModel, OpenAICompatibleEmbedder
from tipeval.llm.ratelimit import RateLimiter

CHAT_OK = {
    "choices": [{"message": {"role": "assistant", "content": "Cevap [1]."}}],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 250, "total_tokens": 1250},
}


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEN_BASE_URL", "https://llm.example/v1")
    monkeypatch.setenv("GEN_API_KEY", "sk-test")


def _spec(**fields: Any) -> ChatModelSpec:
    return ChatModelSpec(
        kind="openai_compatible",
        vendor="v",
        model="m",
        base_url_env="GEN_BASE_URL",
        api_key_env="GEN_API_KEY",
        **fields,
    )


def _recording_client(bodies: list[dict[str, Any]], reply: dict[str, Any]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=reply)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_reasoning_effort_is_sent_and_temperature_can_be_omitted() -> None:
    bodies: list[dict[str, Any]] = []
    spec = _spec(reasoning_effort="low", send_temperature=False)
    OpenAICompatibleChatModel(spec, client=_recording_client(bodies, CHAT_OK)).complete(
        "s", "u", max_output_tokens=64
    )
    assert bodies[0]["reasoning_effort"] == "low"
    assert "temperature" not in bodies[0]


def test_default_payload_is_unchanged() -> None:
    bodies: list[dict[str, Any]] = []
    OpenAICompatibleChatModel(_spec(), client=_recording_client(bodies, CHAT_OK)).complete(
        "s", "u", max_output_tokens=64
    )
    assert set(bodies[0]) == {"model", "messages", "temperature", "max_tokens"}
    assert bodies[0]["temperature"] == 0.0


def test_request_params_reach_the_cache_key(tmp_path: Any) -> None:
    cache = ResponseCache(tmp_path / "c.sqlite")
    plain = CachedChatModel(OpenAICompatibleChatModel(_spec()), cache)
    effort = CachedChatModel(OpenAICompatibleChatModel(_spec(reasoning_effort="low")), cache)
    no_temp = CachedChatModel(
        OpenAICompatibleChatModel(_spec(reasoning_effort="low", send_temperature=False)), cache
    )
    keys = {m.request_key("s", "u", max_output_tokens=8) for m in (plain, effort, no_temp)}
    assert len(keys) == 3
    cache.close()


def test_default_cache_key_is_byte_identical_to_the_old_key(tmp_path: Any) -> None:
    """Existing cache entries must stay valid: a model without extra params keeps its key."""
    cache = ResponseCache(tmp_path / "c.sqlite")
    spec = ChatModelSpec(kind="fake", vendor="v", model="fake-model")
    cached = CachedChatModel(FakeChatModel(spec), cache)
    old_key = ResponseCache.make_key(
        {
            "type": "chat",
            "provider": cached.provider,
            "endpoint": cached.endpoint,
            "model": cached.model,
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u"},
            ],
            "max_output_tokens": 8,
            "temperature": 0.0,
        }
    )
    assert cached.request_key("s", "u", max_output_tokens=8) == old_key
    plain = CachedChatModel(OpenAICompatibleChatModel(_spec()), cache)
    assert plain.request_key("s", "u", max_output_tokens=8) == ResponseCache.make_key(
        {
            "type": "chat",
            "provider": plain.provider,
            "endpoint": plain.endpoint,
            "model": plain.model,
            "messages": [
                {"role": "system", "content": "s"},
                {"role": "user", "content": "u"},
            ],
            "max_output_tokens": 8,
            "temperature": 0.0,
        }
    )
    cache.close()


def test_chat_tokens_per_minute_paces_calls_and_settles_actual_usage() -> None:
    clock = FakeClock()
    limiter = RateLimiter(tokens_per_minute=3000, clock=clock, sleep=clock.sleep)
    bodies: list[dict[str, Any]] = []
    model = OpenAICompatibleChatModel(
        _spec(tokens_per_minute=3000),
        client=_recording_client(bodies, CHAT_OK),
        limiter=limiter,
    )
    for _ in range(2):  # estimate ~ prompt chars + 512; settled to 1,250 each
        model.complete("s", "u", max_output_tokens=512)
    assert clock.waits == []
    model.complete("s", "u", max_output_tokens=512)  # 2,500 + ~514 > 3,000
    assert clock.waits == [pytest.approx(60.0)]


def test_spec_with_limits_builds_a_limiter() -> None:
    model = OpenAICompatibleChatModel(_spec(requests_per_minute=30, tokens_per_minute=8000))
    assert model.limiter is not None
    assert model.limiter.tokens_per_minute == 8000
    assert OpenAICompatibleChatModel(_spec()).limiter is None


def test_embedder_batches_and_paces_by_texts_per_minute() -> None:
    clock = FakeClock()
    seen: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.content)["input"]
        seen.append(texts)
        data = [{"index": i, "embedding": [1.0]} for i in range(len(texts))]
        return httpx.Response(200, json={"data": data})

    spec = EmbeddingSpec(
        kind="openai_compatible",
        model="e",
        base_url_env="GEN_BASE_URL",
        api_key_env="GEN_API_KEY",
        batch_size=2,
        texts_per_minute=2,
    )
    limiter = RateLimiter(requests_per_minute=2, clock=clock, sleep=clock.sleep)
    embedder = OpenAICompatibleEmbedder(
        spec, client=httpx.Client(transport=httpx.MockTransport(handler)), limiter=limiter
    )
    vectors, _ = embedder.embed(["a", "b", "c"])
    assert seen == [["a", "b"], ["c"]]
    assert len(vectors) == 3
    assert clock.waits == [pytest.approx(60.0)]


def test_reranker_gets_max_length() -> None:
    reranker = make_reranker(RerankSpec(enabled=True, model="r", max_length=256))
    assert isinstance(reranker, CrossEncoderReranker)
    assert reranker.max_length == 256
    assert RerankSpec().max_length == 512


def test_new_spec_fields_are_validated() -> None:
    with pytest.raises(ValueError):
        _spec(tokens_per_minute=0)
    with pytest.raises(ValueError):
        EmbeddingSpec(kind="fake", batch_size=0)
    with pytest.raises(ValueError):
        RerankSpec(max_length=0)
