"""Week-2 model-selection pilot (ADR-0005 §6).

The pilot compares embedding models and rerankers before the gold dataset
exists. It uses its own throw-away question set, ``data/pilot/questions.jsonl``,
which is never merged into the gold set.

Each pilot question names its source and quotes a verbatim evidence span from
it. Gold chunks are the chunks of that source whose text contains the quote, so
the questions stay valid under any chunking strategy.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from tipeval.eval.metrics import MetricValue, hit_at_k, mean, reciprocal_rank, summarize
from tipeval.retrieval.text import turkish_casefold
from tipeval.types import Chunk

DEFAULT_PILOT_PATH = Path("data/pilot/questions.jsonl")
MIN_EVIDENCE_WORDS = 5
TOP_K = 5

_WHITESPACE = re.compile(r"\s+")


class PilotError(ValueError):
    """The pilot question file or its inputs are invalid."""


class PilotQuestion(BaseModel):
    """One pilot question tied to a verbatim evidence span of one source."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    id: str
    question: str
    source_id: str
    evidence: str
    topic: str

    @field_validator("id", "question", "source_id", "topic")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value

    @field_validator("evidence")
    @classmethod
    def _long_enough(cls, value: str) -> str:
        if len(value.split()) < MIN_EVIDENCE_WORDS:
            raise ValueError(f"evidence must quote at least {MIN_EVIDENCE_WORDS} words")
        return value


def load_questions(path: Path = DEFAULT_PILOT_PATH) -> list[PilotQuestion]:
    """Read and validate a pilot question file.

    Args:
        path: JSONL file, one :class:`PilotQuestion` per line.

    Returns:
        The questions in file order.

    Raises:
        PilotError: On invalid JSON, an invalid row or a duplicate id.
    """
    questions: list[PilotQuestion] = []
    seen: set[str] = set()
    for lineno, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            question = PilotQuestion.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise PilotError(f"{path}: line {lineno}: {exc}") from exc
        if question.id in seen:
            raise PilotError(f"{path}: line {lineno}: duplicate id {question.id!r}")
        seen.add(question.id)
        questions.append(question)
    return questions


def normalize_text(text: str) -> str:
    """Lower-case (Turkish rules) and collapse whitespace, for quote matching."""
    return _WHITESPACE.sub(" ", turkish_casefold(text)).strip()


def resolve_quotes(
    quotes: Sequence[tuple[str, str, str]], chunks: Sequence[Chunk]
) -> tuple[dict[str, frozenset[str]], list[str]]:
    """Find the chunks of a source that contain a verbatim quote.

    Matching ignores case (Turkish rules) and whitespace, so line breaks from
    PDF parsing do not matter. A quote that spans an overlap window matches
    every chunk that contains it.

    Args:
        quotes: ``(key, source_id, quote)`` triples; keys must be unique.
        chunks: Chunks of one index version.

    Returns:
        The matching chunk ids per key (keys with no match are left out) and
        the keys with no match, in input order.
    """
    by_source: dict[str, list[tuple[str, str]]] = {}
    for chunk in chunks:
        by_source.setdefault(chunk.source_id, []).append(
            (chunk.chunk_id, normalize_text(chunk.text))
        )
    found: dict[str, frozenset[str]] = {}
    missing: list[str] = []
    for key, source_id, quote in quotes:
        needle = normalize_text(quote)
        ids = frozenset(cid for cid, text in by_source.get(source_id, []) if needle in text)
        if ids:
            found[key] = ids
        else:
            missing.append(key)
    return found, missing


def resolve_gold(
    questions: Sequence[PilotQuestion], chunks: Sequence[Chunk]
) -> dict[str, frozenset[str]]:
    """Map each question to the chunks of its source that contain its evidence.

    See :func:`resolve_quotes` for the matching rules.

    Raises:
        PilotError: When any question's evidence is found in no chunk; the
            message lists every such question.
    """
    gold, missing = resolve_quotes([(q.id, q.source_id, q.evidence) for q in questions], chunks)
    if missing:
        raise PilotError(f"evidence not found in any chunk of its source: {', '.join(missing)}")
    return gold


class VectorIndex:
    """In-memory exact search over L2-normalised vectors (duck-types ``DenseStore``)."""

    def __init__(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        """Pair each chunk with its vector.

        Raises:
            PilotError: When counts differ or vectors have different dimensions.
        """
        if len(chunks) != len(vectors):
            raise PilotError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        dims = {len(v) for v in vectors}
        if len(dims) > 1:
            raise PilotError(f"vectors have different dimensions: {sorted(dims)}")
        self._chunks = list(chunks)
        self._vectors = [list(v) for v in vectors]
        self.dimension = dims.pop() if dims else 0

    def dense_search(
        self, index_version: str, query_vector: Sequence[float], k: int
    ) -> list[tuple[Chunk, float]]:
        """Return the ``k`` best ``(chunk, dot product)`` pairs; ties break by chunk id."""
        del index_version  # a single in-memory index has no versions
        if k <= 0:
            return []
        if len(query_vector) != self.dimension:
            raise PilotError(
                f"query vector has {len(query_vector)} dimensions, index has {self.dimension}"
            )
        scored = [
            (chunk, sum(a * b for a, b in zip(vec, query_vector, strict=True)))
            for chunk, vec in zip(self._chunks, self._vectors, strict=True)
        ]
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return scored[:k]


@dataclass(frozen=True, slots=True)
class ArmScore:
    """Retrieval quality of one pilot arm.

    Attributes:
        arm: Arm label, e.g. ``"dense:bge-m3"``.
        n: Number of questions.
        recall_at_5: Share of questions with a gold chunk in the top 5 (M1), with CI.
        mrr: Mean reciprocal rank of the first gold chunk (M2), with CI.
        recall_at_candidates: Share of questions with a gold chunk anywhere in the
            ranking; for a candidate list this is the ceiling a reranker can reach.
    """

    arm: str
    n: int
    recall_at_5: MetricValue
    mrr: MetricValue
    recall_at_candidates: float


def score_arm(
    arm: str,
    rankings: Mapping[str, Sequence[str]],
    gold: Mapping[str, frozenset[str]],
    *,
    n_samples: int = 1000,
    seed: int = 1234,
) -> ArmScore:
    """Score one arm's rankings against the resolved gold chunks.

    Args:
        arm: Arm label.
        rankings: Per question id, retrieved chunk ids best first.
        gold: Per question id, gold chunk ids.
        n_samples: Bootstrap resamples for the CIs.
        seed: Bootstrap seed.

    Raises:
        PilotError: When a gold question has no ranking.
    """
    missing = sorted(set(gold) - set(rankings))
    if missing:
        raise PilotError(f"{arm}: no ranking for {', '.join(missing)}")
    qids = sorted(gold)
    hits = [hit_at_k(rankings[q], gold[q], TOP_K) for q in qids]
    rrs = [reciprocal_rank(rankings[q], gold[q]) for q in qids]
    coverage = [1.0 if set(rankings[q]) & gold[q] else 0.0 for q in qids]
    recall = summarize(hits, mean, n_samples=n_samples, seed=seed)
    mrr_value = summarize(rrs, mean, n_samples=n_samples, seed=seed)
    if recall is None or mrr_value is None:
        raise PilotError(f"{arm}: no questions to score")
    return ArmScore(
        arm=arm,
        n=len(qids),
        recall_at_5=recall,
        mrr=mrr_value,
        recall_at_candidates=mean(coverage),
    )


def parse_env_text(text: str) -> dict[str, str]:
    """Parse ``KEY=VALUE`` lines of a ``.env`` file.

    Comment lines and lines without ``=`` are ignored, surrounding whitespace is
    stripped, and the first uncommented value of a key wins (later duplicates are
    ignored). Values are never logged by callers.
    """
    env: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        if key and key not in env:
            env[key] = value.strip()
    return env


def rate_limit_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Keep only rate-limit headers (``x-ratelimit-*`` and ``retry-after``), lower-cased."""
    kept: dict[str, str] = {}
    for name, value in headers.items():
        lowered = name.lower()
        if lowered.startswith("x-ratelimit") or lowered == "retry-after":
            kept[lowered] = value
    return kept


def chat_reply_text(body: Mapping[str, Any]) -> tuple[str, str]:
    """Return the text of the first chat choice and the shape its content had.

    Shapes: ``"str"`` (plain string), ``"list"`` (content parts; only ``text``
    parts are joined), ``"none"`` (null content), ``"missing"`` (no choice).
    """
    try:
        content = body["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return "", "missing"
    if content is None:
        return "", "none"
    if isinstance(content, str):
        return content, "str"
    if isinstance(content, list):
        texts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        return "".join(texts), "list"
    return str(content), type(content).__name__


def pilot_gold_items(
    questions: Sequence[PilotQuestion], gold: Mapping[str, frozenset[str]]
) -> list[dict[str, Any]]:
    """Turn pilot questions into gold-item records for ``tipeval eval run``.

    This is a stand-in until the real gold set exists (weeks 4-5): the verbatim
    evidence span is used as the gold answer, every item is ``factual``, and
    nobody has reviewed it. The records are written under a separate dataset
    root, never into ``data/dataset/``.

    Args:
        questions: Pilot questions.
        gold: Gold chunk ids per question (from :func:`resolve_gold`).

    Raises:
        PilotError: A question has no gold chunks.
    """
    missing = [q.id for q in questions if not gold.get(q.id)]
    if missing:
        raise PilotError(f"no gold chunks for: {', '.join(missing)}")
    return [
        {
            "id": q.id,
            "question": q.question,
            "gold_answer": q.evidence,
            "supporting_chunk_ids": sorted(gold[q.id]),
            "category": "factual",
            "difficulty": "medium",
            "source_ids": [q.source_id],
            "reviewer": None,
        }
        for q in questions
    ]
