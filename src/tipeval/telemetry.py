"""OpenTelemetry spans that also measure step durations for ``timings_ms``.

No exporter is configured by default, so spans cost almost nothing. Set
``TIPEVAL_OTEL_CONSOLE=1`` to print every span to stdout. Question text is never
recorded as an attribute (demo queries are not stored).
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace

TRACER_NAME = "tipeval"
CONSOLE_ENV = "TIPEVAL_OTEL_CONSOLE"

_setup_lock = threading.Lock()
_configured = False


def configure_tracing() -> None:
    """Install a console exporter once when ``TIPEVAL_OTEL_CONSOLE=1``."""
    global _configured
    with _setup_lock:
        if _configured:
            return
        _configured = True
        if os.environ.get(CONSOLE_ENV, "0").strip() != "1":
            return
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)


def _attribute(value: Any) -> str | bool | int | float:
    if isinstance(value, str | bool | int | float):
        return value
    return str(value)


class StepTimer:
    """Handle yielded by :func:`span`; ``elapsed_ms`` is set when the span ends."""

    def __init__(self, otel_span: trace.Span) -> None:
        self._span = otel_span
        self.elapsed_ms = 0.0

    def set(self, key: str, value: Any) -> None:
        """Add an attribute to the span (non-scalar values are stringified)."""
        self._span.set_attribute(key, _attribute(value))


@contextmanager
def span(name: str, **attributes: Any) -> Iterator[StepTimer]:
    """Open an OTel span and time it.

    Args:
        name: Span name, e.g. ``"retrieval"``.
        **attributes: Span attributes (None values are skipped).

    Yields:
        A :class:`StepTimer` whose ``elapsed_ms`` holds the wall time after exit.
    """
    configure_tracing()
    tracer = trace.get_tracer(TRACER_NAME)
    clean = {k: _attribute(v) for k, v in attributes.items() if v is not None}
    with tracer.start_as_current_span(name, attributes=clean) as otel_span:
        timer = StepTimer(otel_span)
        start = time.perf_counter()
        try:
            yield timer
        finally:
            timer.elapsed_ms = (time.perf_counter() - start) * 1000.0
            otel_span.set_attribute("duration_ms", timer.elapsed_ms)
