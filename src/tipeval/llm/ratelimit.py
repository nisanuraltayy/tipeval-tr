"""Client-side pacing for free-tier API limits (ADR-0005).

Free plans cap requests and tokens per minute (Groq: 8,000 tokens per minute;
Gemini embeddings: 100 texts and 30,000 tokens per minute). Sending faster only
produces HTTP 429 replies, so adapters ask a :class:`RateLimiter` before each
call. The limiter keeps a sliding 60-second window of what was sent and waits
until the next call fits. It is thread-safe, because the eval runner calls
models from several threads.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

WINDOW_S = 60.0
_MIN_SLEEP_S = 0.01


@dataclass
class Ticket:
    """One admitted call: when it was sent and what it counts against the limits."""

    sent_at: float
    requests: int
    tokens: int


class RateLimiter:
    """Sliding-window limit on requests and tokens per minute.

    A call that alone exceeds a limit is admitted when the window is empty, so
    it runs by itself instead of waiting forever.
    """

    def __init__(
        self,
        *,
        requests_per_minute: int | None = None,
        tokens_per_minute: int | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create a limiter; a ``None`` limit is not enforced.

        Raises:
            ValueError: A limit is zero or negative.
        """
        for name, value in (("requests", requests_per_minute), ("tokens", tokens_per_minute)):
            if value is not None and value <= 0:
                raise ValueError(f"{name}_per_minute must be positive, got {value}")
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._sent: deque[Ticket] = deque()

    def _prune(self, now: float) -> None:
        while self._sent and self._sent[0].sent_at <= now - WINDOW_S:
            self._sent.popleft()

    def _fits(self, requests: int, tokens: int) -> bool:
        if self.requests_per_minute is not None:
            used = sum(t.requests for t in self._sent)
            if used + requests > self.requests_per_minute:
                return False
        if self.tokens_per_minute is not None:
            used = sum(t.tokens for t in self._sent)
            if used + tokens > self.tokens_per_minute:
                return False
        return True

    def acquire(self, *, requests: int = 1, tokens: int = 0) -> Ticket:
        """Wait until a call of this size fits in the window, then record it.

        Args:
            requests: Requests the call counts as (a batch of texts may count each).
            tokens: Estimated tokens; correct it afterwards with :meth:`settle`.

        Returns:
            The ticket of the admitted call.
        """
        while True:
            with self._lock:
                now = self._clock()
                self._prune(now)
                if not self._sent or self._fits(requests, tokens):
                    ticket = Ticket(sent_at=now, requests=requests, tokens=tokens)
                    self._sent.append(ticket)
                    return ticket
                wait = self._sent[0].sent_at + WINDOW_S - now
            self._sleep(max(wait, _MIN_SLEEP_S))

    def settle(self, ticket: Ticket, *, actual_tokens: int) -> None:
        """Replace a call's estimated tokens with the usage the API reported."""
        with self._lock:
            ticket.tokens = max(actual_tokens, 0)


CHARS_PER_TOKEN = 3.0


def estimate_tokens(text: str) -> int:
    """Token estimate for Turkish text, slightly on the high side.

    Used before a call, when the real count is not known yet. Groq counted 3.3
    characters per token on the answer prompt (about 10,500 characters, 3,150
    tokens); 3.0 keeps a 10 % margin. An estimate of 2.5 over-reserved by 42 %
    and made every other call wait about 27 s under an 8,000 tokens/minute limit.
    """
    return int(len(text) / CHARS_PER_TOKEN) + 1
