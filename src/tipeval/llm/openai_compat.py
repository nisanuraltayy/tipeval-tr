"""OpenAI-compatible chat and embedding adapters (OpenAI, OpenRouter, vLLM, Ollama)."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx

from tipeval.config import ChatModelSpec, EmbeddingSpec, require_model
from tipeval.llm._http import ProviderError, cost_usd, make_client, post_json, require_env
from tipeval.llm.ratelimit import RateLimiter, estimate_tokens
from tipeval.types import Completion, Usage

PROVIDER = "openai_compatible"


def _limiter(requests_per_minute: int | None, tokens_per_minute: int | None) -> RateLimiter | None:
    if requests_per_minute is None and tokens_per_minute is None:
        return None
    return RateLimiter(requests_per_minute=requests_per_minute, tokens_per_minute=tokens_per_minute)


def _headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


class OpenAICompatibleChatModel:
    """Chat model behind ``POST {base_url}/chat/completions``.

    The API key is optional because local servers (vLLM, Ollama) accept none.
    """

    provider = PROVIDER

    def __init__(
        self,
        spec: ChatModelSpec,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        limiter: RateLimiter | None = None,
    ) -> None:
        """Create the adapter.

        Args:
            spec: Chat model spec; ``model`` must be set.
            client: httpx client (tests pass one with a ``MockTransport``).
            sleep: Retry sleep function.
            limiter: Rate limiter; by default built from the spec's per-minute limits.

        Raises:
            ValueError: Model name or base URL is missing.
        """
        self.model = require_model(spec.model, "Chat")
        self.endpoint = require_env(spec.base_url_env, "OpenAI-compatible base URL").rstrip("/")
        self._api_key = os.environ.get(spec.api_key_env, "").strip()
        self._spec = spec
        self._client = client or make_client()
        self._sleep = sleep
        self.limiter = limiter or _limiter(spec.requests_per_minute, spec.tokens_per_minute)

    @property
    def request_params(self) -> dict[str, Any]:
        """Sampling and reasoning settings sent with every call (part of the cache key).

        Temperature is 0 (ADR-0002) unless the spec turns it off for models that
        ignore or reject it (ADR-0005).
        """
        params: dict[str, Any] = {}
        if self._spec.send_temperature:
            params["temperature"] = 0.0
        if self._spec.reasoning_effort is not None:
            params["reasoning_effort"] = self._spec.reasoning_effort
        return params

    def complete(self, system: str, user: str, *, max_output_tokens: int) -> Completion:
        """Run one chat completion with the spec's sampling and reasoning settings."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **self.request_params,
            "max_tokens": max_output_tokens,
        }
        ticket = None
        if self.limiter is not None:
            estimate = estimate_tokens(system + user) + max_output_tokens
            ticket = self.limiter.acquire(tokens=estimate)
        body = post_json(
            self._client,
            f"{self.endpoint}/chat/completions",
            payload=payload,
            headers=_headers(self._api_key),
            sleep=self._sleep,
        )
        try:
            text = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"unexpected chat response shape: {str(body)[:300]}") from exc
        if not isinstance(text, str):
            raise ProviderError("chat response has no text content")
        usage = body.get("usage") or {}
        input_tokens = int(usage.get("prompt_tokens", 0))
        output_tokens = int(usage.get("completion_tokens", 0))
        if self.limiter is not None and ticket is not None and usage:
            total = int(usage.get("total_tokens", input_tokens + output_tokens))
            self.limiter.settle(ticket, actual_tokens=total)
        return Completion(
            text=text,
            provider=self.provider,
            model=self.model,
            usage=Usage(
                input_tokens,
                output_tokens,
                cost_usd(
                    input_tokens,
                    output_tokens,
                    self._spec.input_usd_per_mtok,
                    self._spec.output_usd_per_mtok,
                ),
            ),
        )


class OpenAICompatibleEmbedder:
    """Embedding model behind ``POST {base_url}/embeddings``."""

    provider = PROVIDER

    def __init__(
        self,
        spec: EmbeddingSpec,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
        batch_size: int | None = None,
        limiter: RateLimiter | None = None,
    ) -> None:
        """Create the adapter.

        Args:
            spec: Embedding spec; ``model`` must be set.
            client: httpx client (tests pass one with a ``MockTransport``).
            sleep: Retry sleep function.
            batch_size: Texts per request; defaults to ``spec.batch_size``.
            limiter: Rate limiter; by default built from the spec's per-minute limits,
                counting every text as one request (as the Gemini free tier does).

        Raises:
            ValueError: Model name or base URL is missing.
        """
        self.model_id = require_model(spec.model, "Embedding")
        self.endpoint = require_env(spec.base_url_env, "OpenAI-compatible base URL").rstrip("/")
        self._api_key = os.environ.get(spec.api_key_env, "").strip()
        self._spec = spec
        self._client = client or make_client()
        self._sleep = sleep
        self._batch_size = batch_size or spec.batch_size
        self.limiter = limiter or _limiter(spec.texts_per_minute, spec.tokens_per_minute)

    def embed(self, texts: Sequence[str]) -> tuple[list[list[float]], Usage]:
        """Embed texts in batches, preserving input order."""
        vectors: list[list[float]] = []
        tokens = 0
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            if self.limiter is not None:
                self.limiter.acquire(
                    requests=len(batch), tokens=sum(estimate_tokens(t) for t in batch)
                )
            body = post_json(
                self._client,
                f"{self.endpoint}/embeddings",
                payload={"model": self.model_id, "input": batch},
                headers=_headers(self._api_key),
                sleep=self._sleep,
            )
            try:
                # Gemini's OpenAI-compatible endpoint omits "index" when it is 0
                # (a proto3 default value), so a missing index means 0.
                data = sorted(body["data"], key=lambda item: int(item.get("index", 0)))
                batch_vectors = [[float(x) for x in item["embedding"]] for item in data]
            except (KeyError, TypeError, ValueError) as exc:
                raise ProviderError(f"unexpected embedding response: {str(body)[:300]}") from exc
            if len(batch_vectors) != len(batch):
                raise ProviderError(
                    f"embedding response has {len(batch_vectors)} vectors for {len(batch)} texts"
                )
            vectors.extend(batch_vectors)
            usage = body.get("usage") or {}
            tokens += int(usage.get("prompt_tokens", usage.get("total_tokens", 0)))
        return vectors, Usage(tokens, 0, cost_usd(tokens, 0, self._spec.input_usd_per_mtok, 0.0))
