"""Sliding-window rate limiter for free-tier APIs (ADR-0005)."""

from __future__ import annotations

import pytest

from tipeval.llm.ratelimit import RateLimiter, estimate_tokens


class FakeClock:
    """Manual clock; ``sleep`` advances it and records the wait."""

    def __init__(self) -> None:
        self.now = 1000.0
        self.waits: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds


def _limiter(clock: FakeClock, **limits: int) -> RateLimiter:
    return RateLimiter(clock=clock, sleep=clock.sleep, **limits)


def test_requests_per_minute_waits_for_the_oldest_to_expire() -> None:
    clock = FakeClock()
    limiter = _limiter(clock, requests_per_minute=2)
    limiter.acquire()
    clock.now += 10
    limiter.acquire()
    assert clock.waits == []
    limiter.acquire()  # the first request leaves the window at t0 + 60
    assert clock.waits == [pytest.approx(50.0)]


def test_tokens_per_minute_counts_estimates() -> None:
    clock = FakeClock()
    limiter = _limiter(clock, tokens_per_minute=8000)
    limiter.acquire(tokens=5000)
    limiter.acquire(tokens=2000)
    assert clock.waits == []
    limiter.acquire(tokens=2000)
    assert clock.waits == [pytest.approx(60.0)]


def test_settle_replaces_the_estimate_with_actual_usage() -> None:
    clock = FakeClock()
    limiter = _limiter(clock, tokens_per_minute=8000)
    ticket = limiter.acquire(tokens=7000)
    limiter.settle(ticket, actual_tokens=2000)
    limiter.acquire(tokens=5000)
    assert clock.waits == []


def test_request_larger_than_the_limit_runs_alone() -> None:
    clock = FakeClock()
    limiter = _limiter(clock, tokens_per_minute=1000)
    limiter.acquire(tokens=5000)  # an empty window admits it instead of waiting forever
    assert clock.waits == []
    limiter.acquire(tokens=10)
    assert clock.waits == [pytest.approx(60.0)]


def test_batch_counts_as_several_requests() -> None:
    clock = FakeClock()
    limiter = _limiter(clock, requests_per_minute=40)
    limiter.acquire(requests=30)
    limiter.acquire(requests=10)
    assert clock.waits == []
    limiter.acquire(requests=10)
    assert clock.waits == [pytest.approx(60.0)]


def test_no_limits_never_waits() -> None:
    clock = FakeClock()
    limiter = _limiter(clock)
    for _ in range(100):
        limiter.acquire(requests=5, tokens=10_000)
    assert clock.waits == []


def test_limits_must_be_positive() -> None:
    with pytest.raises(ValueError):
        RateLimiter(requests_per_minute=0)
    with pytest.raises(ValueError):
        RateLimiter(tokens_per_minute=-1)


def test_estimate_tokens_matches_measured_turkish_ratio() -> None:
    """Groq counted ~3.3 characters per token on a 10,421-character answer prompt (3,142 tokens)."""
    estimate = estimate_tokens("ç" * 10_421)
    assert 3_142 <= estimate <= int(3_142 * 1.15)
