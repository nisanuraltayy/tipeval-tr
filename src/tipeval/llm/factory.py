"""Build model adapters from config specs (FR-10)."""

from __future__ import annotations

from tipeval.config import ChatModelSpec, EmbeddingSpec, RerankSpec, require_model
from tipeval.llm.anthropic import AnthropicChatModel
from tipeval.llm.base import ChatModel, Embedder, Reranker
from tipeval.llm.cache import CachedChatModel, CachedEmbedder, ResponseCache
from tipeval.llm.fake import FakeChatModel, FakeEmbedder, FakeReranker
from tipeval.llm.local import CrossEncoderReranker, SentenceTransformerEmbedder
from tipeval.llm.openai_compat import OpenAICompatibleChatModel, OpenAICompatibleEmbedder


def make_chat_model(spec: ChatModelSpec, *, cache: ResponseCache | None) -> ChatModel:
    """Return the chat model for a spec, wrapped with the response cache if given.

    Args:
        spec: Chat model spec (``openai_compatible``, ``anthropic`` or ``fake``).
        cache: Response cache (ADR-0003) or None.

    Raises:
        ValueError: Model name, base URL or key missing for a real provider.
    """
    model: ChatModel
    if spec.kind == "openai_compatible":
        model = OpenAICompatibleChatModel(spec)
    elif spec.kind == "anthropic":
        model = AnthropicChatModel(spec)
    elif spec.kind == "fake":
        model = FakeChatModel(spec)
    else:  # pragma: no cover - guarded by the config Literal
        raise ValueError(f"unknown chat model kind: {spec.kind}")
    return CachedChatModel(model, cache) if cache is not None else model


def make_embedder(spec: EmbeddingSpec, *, cache: ResponseCache | None = None) -> Embedder:
    """Return the embedder for a spec, wrapped with the response cache if given.

    Args:
        spec: Embedding spec (``openai_compatible``, ``sentence_transformers`` or ``fake``).
        cache: Response cache or None.

    Raises:
        ValueError: Model name or base URL missing for a real provider.
    """
    embedder: Embedder
    if spec.kind == "openai_compatible":
        embedder = OpenAICompatibleEmbedder(spec)
    elif spec.kind == "sentence_transformers":
        embedder = SentenceTransformerEmbedder(require_model(spec.model, "Embedding"))
    elif spec.kind == "fake":
        embedder = FakeEmbedder(spec)
    else:  # pragma: no cover - guarded by the config Literal
        raise ValueError(f"unknown embedding kind: {spec.kind}")
    return CachedEmbedder(embedder, cache, provider=spec.kind) if cache is not None else embedder


def make_reranker(spec: RerankSpec) -> Reranker:
    """Return the reranker for a spec.

    Args:
        spec: Rerank spec (``sentence_transformers`` or ``fake``).

    Raises:
        ValueError: Model name missing for the cross-encoder.
    """
    if spec.kind == "sentence_transformers":
        return CrossEncoderReranker(
            require_model(spec.model, "Reranker"), max_length=spec.max_length
        )
    if spec.kind == "fake":
        return FakeReranker(spec)
    raise ValueError(f"unknown reranker kind: {spec.kind}")  # pragma: no cover
