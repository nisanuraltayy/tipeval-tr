"""Provider adapters over httpx (FR-10): payloads, retries, usage and cost."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from tipeval.config import ChatModelSpec, EmbeddingSpec, RerankSpec
from tipeval.llm._http import ProviderError, cost_usd, post_json
from tipeval.llm.anthropic import AnthropicChatModel, messages_url
from tipeval.llm.cache import CachedChatModel, ResponseCache
from tipeval.llm.factory import make_chat_model, make_embedder, make_reranker
from tipeval.llm.fake import FakeChatModel
from tipeval.llm.openai_compat import OpenAICompatibleChatModel, OpenAICompatibleEmbedder
from tipeval.types import Usage

Handler = Callable[[httpx.Request], httpx.Response]


class Recorder:
    """MockTransport handler that replays scripted responses and records requests."""

    def __init__(self, *responses: httpx.Response) -> None:
        self.responses = list(responses)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.responses.pop(0)

    def bodies(self) -> list[dict[str, Any]]:
        return [json.loads(r.content) for r in self.requests]


def _client(handler: Handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture
def sleeps() -> list[float]:
    return []


@pytest.fixture
def openai_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEN_BASE_URL", "https://llm.example/v1/")
    monkeypatch.setenv("GEN_API_KEY", "sk-test")


CHAT_SPEC = ChatModelSpec(
    kind="openai_compatible",
    vendor="vendor-a",
    model="gen-model",
    base_url_env="GEN_BASE_URL",
    api_key_env="GEN_API_KEY",
    input_usd_per_mtok=2.0,
    output_usd_per_mtok=8.0,
)

CHAT_OK = {
    "choices": [{"message": {"role": "assistant", "content": "Cevap [1]."}}],
    "usage": {"prompt_tokens": 1000, "completion_tokens": 250},
}


def test_openai_chat_payload_usage_and_cost(openai_env: None, sleeps: list[float]) -> None:
    handler = Recorder(httpx.Response(200, json=CHAT_OK))
    model = OpenAICompatibleChatModel(CHAT_SPEC, client=_client(handler), sleep=sleeps.append)
    completion = model.complete("Sistem", "Kullanıcı", max_output_tokens=300)
    request = handler.requests[0]
    assert str(request.url) == "https://llm.example/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer sk-test"
    assert handler.bodies()[0] == {
        "model": "gen-model",
        "messages": [
            {"role": "system", "content": "Sistem"},
            {"role": "user", "content": "Kullanıcı"},
        ],
        "temperature": 0.0,
        "max_tokens": 300,
    }
    assert completion.text == "Cevap [1]."
    assert (completion.provider, completion.model) == ("openai_compatible", "gen-model")
    assert completion.usage == Usage(1000, 250, pytest.approx(0.004))
    assert completion.cached is False
    assert sleeps == []


def test_openai_chat_without_api_key_sends_no_auth(
    monkeypatch: pytest.MonkeyPatch, openai_env: None
) -> None:
    monkeypatch.delenv("GEN_API_KEY")
    handler = Recorder(httpx.Response(200, json=CHAT_OK))
    OpenAICompatibleChatModel(CHAT_SPEC, client=_client(handler)).complete(
        "s", "u", max_output_tokens=8
    )
    assert "authorization" not in handler.requests[0].headers


def test_retry_on_429_and_5xx_with_backoff(openai_env: None, sleeps: list[float]) -> None:
    handler = Recorder(
        httpx.Response(429, json={"error": "rate"}),
        httpx.Response(503, text="busy"),
        httpx.Response(200, json=CHAT_OK),
    )
    model = OpenAICompatibleChatModel(CHAT_SPEC, client=_client(handler), sleep=sleeps.append)
    assert model.complete("s", "u", max_output_tokens=8).text == "Cevap [1]."
    assert len(handler.requests) == 3
    assert sleeps == [1.0, 2.0]


def test_retry_after_header_is_honoured_and_capped(sleeps: list[float]) -> None:
    handler = Recorder(
        httpx.Response(429, headers={"retry-after": "3"}),
        httpx.Response(429, headers={"retry-after": "999"}),
        httpx.Response(200, json={"ok": True}),
    )
    body = post_json(
        _client(handler), "https://x.example/p", payload={}, headers={}, sleep=sleeps.append
    )
    assert body == {"ok": True}
    assert sleeps == [3.0, 30.0]


def test_retries_exhausted_raises(openai_env: None, sleeps: list[float]) -> None:
    handler = Recorder(*[httpx.Response(429, text="slow down") for _ in range(4)])
    model = OpenAICompatibleChatModel(CHAT_SPEC, client=_client(handler), sleep=sleeps.append)
    with pytest.raises(ProviderError, match="HTTP 429"):
        model.complete("s", "u", max_output_tokens=8)
    assert len(handler.requests) == 4
    assert sleeps == [1.0, 2.0, 4.0]


def test_client_error_is_not_retried(sleeps: list[float]) -> None:
    handler = Recorder(httpx.Response(400, text="bad request"))
    with pytest.raises(ProviderError, match="HTTP 400"):
        post_json(
            _client(handler), "https://x.example/p", payload={}, headers={}, sleep=sleeps.append
        )
    assert len(handler.requests) == 1
    assert sleeps == []


def test_transport_error_is_retried(sleeps: list[float]) -> None:
    attempts: list[int] = []

    def flaky(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, json={"ok": 1})

    body = post_json(
        _client(flaky), "https://x.example/p", payload={}, headers={}, sleep=sleeps.append
    )
    assert body == {"ok": 1}
    assert sleeps == [1.0]


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json=[1, 2]),
        httpx.Response(200, json={"choices": []}),
    ],
)
def test_malformed_chat_responses_raise(openai_env: None, response: httpx.Response) -> None:
    model = OpenAICompatibleChatModel(CHAT_SPEC, client=_client(Recorder(response)))
    with pytest.raises(ProviderError):
        model.complete("s", "u", max_output_tokens=8)


EMBED_SPEC = EmbeddingSpec(
    kind="openai_compatible",
    model="embed-model",
    base_url_env="GEN_BASE_URL",
    api_key_env="GEN_API_KEY",
    input_usd_per_mtok=0.5,
)


def _embedding_response(request: httpx.Request) -> httpx.Response:
    texts = json.loads(request.content)["input"]
    data = [
        {"index": i, "embedding": [float(len(t)), float(i)]}
        for i, t in reversed(list(enumerate(texts)))
    ]
    return httpx.Response(200, json={"data": data, "usage": {"prompt_tokens": 10 * len(texts)}})


def test_openai_embeddings_batch_order_usage_and_cost(openai_env: None) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return _embedding_response(request)

    embedder = OpenAICompatibleEmbedder(EMBED_SPEC, client=_client(handler), batch_size=2)
    vectors, usage = embedder.embed(["a", "bb", "ccc"])
    assert [str(r.url) for r in requests] == ["https://llm.example/v1/embeddings"] * 2
    assert [json.loads(r.content) for r in requests] == [
        {"model": "embed-model", "input": ["a", "bb"]},
        {"model": "embed-model", "input": ["ccc"]},
    ]
    assert vectors == [[1.0, 0.0], [2.0, 1.0], [3.0, 0.0]]
    assert usage == Usage(30, 0, pytest.approx(30 * 0.5 / 1_000_000))


def test_embeddings_missing_index_means_zero(openai_env: None) -> None:
    """Gemini's OpenAI-compatible endpoint omits ``index`` when it is 0 (proto3 default)
    and sends no ``usage``."""
    response = httpx.Response(
        200,
        json={
            "object": "list",
            "data": [
                {"object": "embedding", "index": 1, "embedding": [2.0]},
                {"object": "embedding", "embedding": [1.0]},
            ],
            "model": "gemini-embedding-001",
        },
    )
    embedder = OpenAICompatibleEmbedder(EMBED_SPEC, client=_client(Recorder(response)))
    vectors, usage = embedder.embed(["a", "b"])
    assert vectors == [[1.0], [2.0]]
    assert usage == Usage(0, 0, 0.0)


def test_embedding_count_mismatch_raises(openai_env: None) -> None:
    response = httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0]}]})
    embedder = OpenAICompatibleEmbedder(EMBED_SPEC, client=_client(Recorder(response)))
    with pytest.raises(ProviderError, match="1 vectors for 2 texts"):
        embedder.embed(["a", "b"])


ANTHROPIC_SPEC = ChatModelSpec(
    kind="anthropic",
    vendor="anthropic",
    model="claude-test",
    base_url_env="ANTHROPIC_BASE_URL",
    api_key_env="ANTHROPIC_API_KEY",
    input_usd_per_mtok=3.0,
    output_usd_per_mtok=15.0,
)


def test_anthropic_messages_payload_usage_and_cost(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ak-test")
    handler = Recorder(
        httpx.Response(529, text="overloaded"),
        httpx.Response(
            200,
            json={
                "content": [
                    {"type": "text", "text": "Birinci [1]. "},
                    {"type": "tool_use", "id": "x"},
                    {"type": "text", "text": "İkinci [2]."},
                ],
                "usage": {"input_tokens": 2000, "output_tokens": 100},
            },
        ),
    )
    model = AnthropicChatModel(ANTHROPIC_SPEC, client=_client(handler), sleep=sleeps.append)
    completion = model.complete("Sistem", "Soru", max_output_tokens=256)
    request = handler.requests[-1]
    assert str(request.url) == "https://api.anthropic.com/v1/messages"
    assert request.headers["x-api-key"] == "ak-test"
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert handler.bodies()[-1] == {
        "model": "claude-test",
        "max_tokens": 256,
        "temperature": 0.0,
        "system": "Sistem",
        "messages": [{"role": "user", "content": "Soru"}],
    }
    assert completion.text == "Birinci [1]. İkinci [2]."
    assert completion.provider == "anthropic"
    assert completion.usage == Usage(2000, 100, pytest.approx(0.0075))
    assert sleeps == [1.0]


def test_anthropic_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        AnthropicChatModel(ANTHROPIC_SPEC)


@pytest.mark.parametrize(
    ("base", "url"),
    [
        ("https://api.anthropic.com", "https://api.anthropic.com/v1/messages"),
        ("https://proxy.example/v1/", "https://proxy.example/v1/messages"),
    ],
)
def test_messages_url(base: str, url: str) -> None:
    assert messages_url(base) == url


def test_cost_usd() -> None:
    assert cost_usd(1_000_000, 500_000, 2.0, 8.0) == pytest.approx(6.0)
    assert cost_usd(0, 0, 2.0, 8.0) == 0.0


@pytest.mark.parametrize(
    "build",
    [
        lambda: make_chat_model(ChatModelSpec(kind="openai_compatible", model=None), cache=None),
        lambda: make_chat_model(ChatModelSpec(kind="anthropic", model=None), cache=None),
        lambda: make_embedder(EmbeddingSpec(kind="openai_compatible", model=None)),
        lambda: make_embedder(EmbeddingSpec(kind="sentence_transformers", model=None)),
        lambda: make_reranker(RerankSpec(enabled=True, kind="sentence_transformers")),
    ],
)
def test_null_model_name_fails_with_adr_pointer(build: Callable[[], object]) -> None:
    with pytest.raises(ValueError, match="not chosen yet"):
        build()


def test_openai_requires_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEN_BASE_URL", raising=False)
    with pytest.raises(ValueError, match="GEN_BASE_URL"):
        OpenAICompatibleChatModel(CHAT_SPEC)


def test_factory_wraps_with_cache(tmp_path: Path) -> None:
    spec = ChatModelSpec(kind="fake", model="fake-extractive")
    assert isinstance(make_chat_model(spec, cache=None), FakeChatModel)
    cache = ResponseCache(tmp_path / "llm.sqlite")
    try:
        assert isinstance(make_chat_model(spec, cache=cache), CachedChatModel)
    finally:
        cache.close()
