"""Deterministic fake models for tests and the offline smoke run.

They are not language models; numbers produced with them must never be reported.
:class:`FakeChatModel` plays two roles: the extractive generator, and the judge
for the ``judge_correctness`` / ``judge_faithfulness`` prompts (recognised by the
section headings of their user message), where it answers with the strict JSON
those prompts ask for.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence

from tipeval.config import ChatModelSpec, EmbeddingSpec, RerankSpec
from tipeval.generate import DISCLAIMER, INSUFFICIENT_CONTEXT_ANSWER, is_insufficient
from tipeval.llm._http import cost_usd
from tipeval.retrieval.text import analyze
from tipeval.types import Completion, RetrievedPassage, Usage

PROVIDER = "fake"
FAKE_EMBEDDING_DIM = 256

# Passage 1 as rendered by ``tipeval.generate.format_passages``: a ``[1] ...``
# header line, then the body up to the next passage header or the question.
_FIRST_PASSAGE = re.compile(r"^\[1\][^\n]*\n(?P<body>.*?)(?=^\[\d+\]|^Soru:|\Z)", re.M | re.S)
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+")
_WHITESPACE = re.compile(r"\s+")

# Judge prompts (prompts/judge_*.v1.md): upper-case section headings in the user
# message, followed by a closing instruction paragraph that is not content.
_JUDGE_HEADING = re.compile(
    r"^(QUESTION|GOLD ANSWER|SYSTEM ANSWER|ANSWER|CITED PASSAGES):[ \t]*$", re.M
)
_JUDGE_TRAILER = re.compile(r"\n\n[^\n]*Reply with the JSON object only[^\n]*\s*\Z")
_CITED_PASSAGE = re.compile(r"^\[(\d+)\][ \t]*(?P<text>.*?)(?=^\[\d+\]|\Z)", re.M | re.S)
_CITATION_MARK = re.compile(r"\[\s*\d+(?:\s*[-–,;]\s*\d+)*\s*\]")
_NOTE_LINE = re.compile(r"^\s*Not:.*$", re.M)
_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?…])")

# Share of the gold answer's content stems the answer must contain.
CORRECT_MIN_OVERLAP = 0.75
PARTIAL_MIN_OVERLAP = 0.25
# Share of a claim's content stems the cited passages must contain.
SUPPORTED_MIN_OVERLAP = 0.6


def first_sentence(text: str) -> str:
    """Return the first sentence of a text, whitespace-collapsed."""
    collapsed = _WHITESPACE.sub(" ", text).strip()
    return _SENTENCE_END.split(collapsed, maxsplit=1)[0] if collapsed else ""


def _judge_sections(user: str) -> dict[str, str]:
    """Split a judge user message into ``{heading: body}``; empty for other prompts."""
    text = _JUDGE_TRAILER.sub("", user)
    parts = _JUDGE_HEADING.split(text)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}


def _answer_body(answer: str) -> str:
    """Drop the FR-13 note (``Not: ...``) from an answer."""
    return _NOTE_LINE.sub("", answer.replace(DISCLAIMER, "")).strip()


def _content_terms(text: str) -> set[str]:
    """Turkish-stemmed content words, citation markers removed."""
    return set(analyze(_CITATION_MARK.sub(" ", text)))


def judge_correctness(gold_answer: str, answer: str) -> dict[str, str]:
    """Grade an answer by the share of gold content stems it contains.

    Returns:
        ``{"label", "rationale"}`` as ``prompts/judge_correctness.v1.md`` asks.
    """
    gold = _content_terms(gold_answer)
    found = gold & _content_terms(_answer_body(answer))
    share = len(found) / len(gold) if gold else 0.0
    if share >= CORRECT_MIN_OVERLAP:
        label = "correct"
    elif share >= PARTIAL_MIN_OVERLAP:
        label = "partial"
    else:
        label = "incorrect"
    rationale = f"Fake judge: {len(found)} of {len(gold)} gold content stems are in the answer."
    return {"label": label, "rationale": rationale}


def judge_faithfulness(answer: str, cited_passages: str) -> dict[str, list[dict[str, object]]]:
    """Treat each answer sentence as a claim and check it against the cited passages.

    A claim is supported when at least :data:`SUPPORTED_MIN_OVERLAP` of its
    content stems occur in the cited passages; its passages are those sharing a
    stem with it. The note, citation-only fragments and the insufficient-context
    sentence are not claims.

    Returns:
        ``{"claims": [...]}`` as ``prompts/judge_faithfulness.v1.md`` asks.
    """
    passages = {
        int(m.group(1)): _content_terms(m.group("text"))
        for m in _CITED_PASSAGE.finditer(cited_passages)
    }
    known = set().union(*passages.values()) if passages else set()
    claims: list[dict[str, object]] = []
    body = _WHITESPACE.sub(" ", _answer_body(answer)).strip()
    for sentence in _SENTENCE_END.split(body) if body else []:
        claim = _WHITESPACE.sub(" ", _CITATION_MARK.sub("", sentence)).strip()
        claim = _SPACE_BEFORE_PUNCT.sub(r"\1", claim)
        terms = _content_terms(claim)
        if not terms or is_insufficient(claim):
            continue
        supported = len(terms & known) / len(terms) >= SUPPORTED_MIN_OVERLAP
        support = sorted(n for n, words in passages.items() if terms & words) if supported else []
        claims.append({"claim": claim, "supported": supported, "passages": support})
    return {"claims": claims}


def _judge_reply(user: str) -> str | None:
    """Return the JSON reply for a judge prompt, or None for a generation prompt."""
    sections = _judge_sections(user)
    if "GOLD ANSWER" in sections and "SYSTEM ANSWER" in sections:
        verdict: object = judge_correctness(sections["GOLD ANSWER"], sections["SYSTEM ANSWER"])
    elif "ANSWER" in sections and "CITED PASSAGES" in sections:
        verdict = judge_faithfulness(sections["ANSWER"], sections["CITED PASSAGES"])
    else:
        return None
    return json.dumps(verdict, ensure_ascii=False)


class FakeChatModel:
    """Extractive fake generator that doubles as a deterministic judge.

    As a generator it quotes the first sentence of passage ``[1]`` and cites it;
    without a passage block it returns the fixed insufficient-context sentence.
    For the judge prompts it returns the JSON verdict of :func:`judge_correctness`
    or :func:`judge_faithfulness`.
    """

    provider = PROVIDER
    endpoint = "fake"

    def __init__(self, spec: ChatModelSpec) -> None:
        """Create the fake; prices from the spec still apply to word counts."""
        self.model = spec.model or "fake-extractive"
        self._spec = spec

    def complete(self, system: str, user: str, *, max_output_tokens: int) -> Completion:
        """Return the deterministic answer (or judge verdict) for the prompt."""
        judged = _judge_reply(user)
        if judged is not None:
            text = judged  # never truncated: a cut JSON reply would be a judge error
        else:
            match = _FIRST_PASSAGE.search(user)
            sentence = first_sentence(match.group("body")) if match else ""
            text = f"{sentence} [1]" if sentence else INSUFFICIENT_CONTEXT_ANSWER
            words = text.split()
            if len(words) > max_output_tokens:
                text = " ".join(words[:max_output_tokens])
        input_tokens = len(system.split()) + len(user.split())
        output_tokens = len(text.split())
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


def hashed_bow_vector(text: str, dim: int = FAKE_EMBEDDING_DIM) -> list[float]:
    """L2-normalised hashed bag of Turkish-stemmed tokens.

    Args:
        text: Raw text.
        dim: Vector dimension.

    Returns:
        A unit vector (all zeros when the text has no content tokens).
    """
    vector = [0.0] * dim
    for token in analyze(text):
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        vector[int.from_bytes(digest, "big") % dim] += 1.0
    norm = math.sqrt(sum(x * x for x in vector))
    return [x / norm for x in vector] if norm else vector


class FakeEmbedder:
    """Hashed bag-of-words embedder (dim 256), so dense search ranks sensibly."""

    provider = PROVIDER
    endpoint = "fake"

    def __init__(self, spec: EmbeddingSpec) -> None:
        """Create the fake embedder."""
        self.model_id = spec.model or "fake-hash-256"
        self._spec = spec

    def embed(self, texts: Sequence[str]) -> tuple[list[list[float]], Usage]:
        """Embed texts; usage counts analysed tokens."""
        vectors = [hashed_bow_vector(t) for t in texts]
        tokens = sum(len(analyze(t)) for t in texts)
        return vectors, Usage(tokens, 0, cost_usd(tokens, 0, self._spec.input_usd_per_mtok, 0.0))


def overlap_score(query: str, text: str) -> float:
    """Fraction of distinct query stems that also occur in the text."""
    query_terms = set(analyze(query))
    if not query_terms:
        return 0.0
    return len(query_terms & set(analyze(text))) / len(query_terms)


class FakeReranker:
    """Token-overlap reranker; ties keep the first-stage order."""

    def __init__(self, spec: RerankSpec) -> None:
        """Create the fake reranker."""
        self.model_id = spec.model or "fake-overlap"

    def rerank(
        self, query: str, passages: Sequence[RetrievedPassage], top_n: int
    ) -> list[RetrievedPassage]:
        """Return the ``top_n`` passages by overlap, re-ranked from 1."""
        scored = sorted(
            ((overlap_score(query, p.chunk.text), p) for p in passages),
            key=lambda item: (-item[0], item[1].rank),
        )[: max(top_n, 0)]
        return [
            RetrievedPassage(
                chunk=p.chunk, score=score, rank=rank, retriever=f"{p.retriever}+rerank"
            )
            for rank, (score, p) in enumerate(scored, start=1)
        ]
