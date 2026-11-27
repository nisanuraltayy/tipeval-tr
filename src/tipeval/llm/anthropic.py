"""Anthropic Messages API adapter (plain httpx, no SDK)."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

import httpx

from tipeval.config import ChatModelSpec, require_model
from tipeval.llm._http import ProviderError, cost_usd, make_client, post_json, require_env
from tipeval.types import Completion, Usage

PROVIDER = "anthropic"
DEFAULT_BASE_URL = "https://api.anthropic.com"
API_VERSION = "2023-06-01"


def messages_url(base_url: str) -> str:
    """Return the Messages endpoint for a base URL with or without ``/v1``."""
    base = base_url.rstrip("/")
    return f"{base}/messages" if base.endswith("/v1") else f"{base}/v1/messages"


class AnthropicChatModel:
    """Chat model behind ``POST {base_url}/v1/messages``.

    The base URL comes from ``spec.base_url_env`` and falls back to the public
    API when that variable is unset; the API key variable is required.
    """

    provider = PROVIDER

    def __init__(
        self,
        spec: ChatModelSpec,
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create the adapter.

        Args:
            spec: Chat model spec; ``model`` must be set.
            client: httpx client (tests pass one with a ``MockTransport``).
            sleep: Retry sleep function.

        Raises:
            ValueError: Model name or API key is missing.
        """
        self.model = require_model(spec.model, "Chat")
        base = os.environ.get(spec.base_url_env, "").strip() or DEFAULT_BASE_URL
        self.endpoint = messages_url(base)
        self._api_key = require_env(spec.api_key_env, "Anthropic API key")
        self._spec = spec
        self._client = client or make_client()
        self._sleep = sleep

    def complete(self, system: str, user: str, *, max_output_tokens: int) -> Completion:
        """Run one Messages call at temperature 0."""
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_output_tokens,
            "temperature": 0.0,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": API_VERSION,
            "content-type": "application/json",
        }
        body = post_json(
            self._client, self.endpoint, payload=payload, headers=headers, sleep=self._sleep
        )
        blocks = body.get("content")
        if not isinstance(blocks, list):
            raise ProviderError(f"unexpected Messages response shape: {str(body)[:300]}")
        text = "".join(
            str(block.get("text", ""))
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        )
        usage = body.get("usage") or {}
        input_tokens = int(usage.get("input_tokens", 0))
        output_tokens = int(usage.get("output_tokens", 0))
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
