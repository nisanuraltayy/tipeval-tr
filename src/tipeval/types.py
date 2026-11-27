"""Core value types shared by the data, query and eval pipelines."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


@dataclass(frozen=True, slots=True)
class Chunk:
    """One retrievable passage.

    Attributes:
        chunk_id: Stable id ``"<source_id>#<ordinal:04d>"``; the gold set cites these ids.
        source_id: Id of the inventory source the chunk was cut from.
        ordinal: 0-based position of the chunk inside its source.
        text: Passage text.
        heading_path: Heading hierarchy above the passage, outermost first.
    """

    chunk_id: str
    source_id: str
    ordinal: int
    text: str
    heading_path: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RetrievedPassage:
    """A chunk returned by a retriever, with its 1-based rank."""

    chunk: Chunk
    score: float
    rank: int
    retriever: str


@dataclass(frozen=True, slots=True)
class Usage:
    """Token usage and cost of one or more model calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cost_usd + other.cost_usd,
        )


@dataclass(frozen=True, slots=True)
class Completion:
    """Result of one chat-model call."""

    text: str
    provider: str
    model: str
    usage: Usage
    cached: bool = False


class Decision(StrEnum):
    """What the query pipeline did with a question."""

    ANSWERED = "answered"
    INSUFFICIENT_CONTEXT = "insufficient_context"
    REFUSED_EMERGENCY = "refused_emergency"
    REFUSED_MEDICAL_ADVICE = "refused_medical_advice"

    @property
    def is_refusal(self) -> bool:
        """True for every decision that does not answer from sources."""
        return self is not Decision.ANSWERED


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Everything the eval pipeline needs to score one question.

    Attributes:
        citations: 1-based passage numbers cited in the answer (``[1]`` -> 1).
        timings_ms: Per-step wall time, e.g. ``{"retrieval": 41.2, "generation": 980.0}``.
    """

    question: str
    answer: str
    decision: Decision
    passages: tuple[RetrievedPassage, ...]
    citations: tuple[int, ...]
    usage: Usage
    timings_ms: dict[str, float] = field(default_factory=dict)
    config_id: str = ""
    index_version: str = ""
    prompt_version: str = ""
