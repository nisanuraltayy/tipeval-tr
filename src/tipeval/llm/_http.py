"""Shared HTTP plumbing for provider adapters: env lookup, timeouts, retries."""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping
from typing import Any

import httpx

DEFAULT_TIMEOUT = httpx.Timeout(60.0, connect=10.0)
MAX_RETRIES = 3
BACKOFF_BASE_S = 1.0
MAX_RETRY_AFTER_S = 30.0


class ProviderError(RuntimeError):
    """A model provider returned an error or could not be reached."""


def require_env(name: str, what: str) -> str:
    """Return a non-empty environment variable or raise ``ValueError``.

    Args:
        name: Variable name, e.g. ``GEN_BASE_URL``.
        what: Human description used in the error message.
    """
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"{what}: environment variable {name} is not set")
    return value


def make_client() -> httpx.Client:
    """Return a sync httpx client with the default timeouts."""
    return httpx.Client(timeout=DEFAULT_TIMEOUT)


def _retry_after(response: httpx.Response) -> float | None:
    header = response.headers.get("retry-after")
    if header is None:
        return None
    try:
        return min(max(float(header), 0.0), MAX_RETRY_AFTER_S)
    except ValueError:
        return None


def _retryable(status: int) -> bool:
    return status == 429 or status >= 500


def post_json(
    client: httpx.Client,
    url: str,
    *,
    payload: Mapping[str, Any],
    headers: Mapping[str, str],
    max_retries: int = MAX_RETRIES,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """POST JSON and return the decoded JSON body.

    Retries up to ``max_retries`` times on 429, 5xx and transport errors with
    exponential backoff (1 s, 2 s, 4 s) or the server's ``Retry-After``.

    Args:
        client: httpx client.
        url: Full endpoint URL.
        payload: JSON body.
        headers: Request headers.
        max_retries: Retries after the first attempt.
        sleep: Sleep function (injected in tests).

    Returns:
        The response JSON object.

    Raises:
        ProviderError: Non-retryable status, retries exhausted or invalid JSON.
    """
    for attempt in range(max_retries + 1):
        delay = BACKOFF_BASE_S * (2**attempt)
        try:
            response = client.post(url, json=dict(payload), headers=dict(headers))
        except httpx.TransportError as exc:
            if attempt == max_retries:
                raise ProviderError(f"POST {url} failed: {exc}") from exc
            sleep(delay)
            continue
        if _retryable(response.status_code) and attempt < max_retries:
            retry_after = _retry_after(response)
            sleep(delay if retry_after is None else retry_after)
            continue
        if response.status_code >= 400:
            raise ProviderError(
                f"POST {url} returned HTTP {response.status_code}: {response.text[:500]}"
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise ProviderError(f"POST {url} returned non-JSON body") from exc
        if not isinstance(body, dict):
            raise ProviderError(f"POST {url} returned a non-object JSON body")
        return body
    raise ProviderError(f"POST {url} failed after {max_retries} retries")  # pragma: no cover


def cost_usd(
    input_tokens: int, output_tokens: int, input_per_mtok: float, output_per_mtok: float
) -> float:
    """Return the USD cost of a call from token counts and per-million prices."""
    return (input_tokens * input_per_mtok + output_tokens * output_per_mtok) / 1_000_000
