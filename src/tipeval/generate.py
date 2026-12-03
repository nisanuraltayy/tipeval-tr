"""Cited answer generation (FR-8, FR-9, FR-13).

The prompt file has a ``## System`` and a ``## User`` section (an optional
leading HTML comment documents it) with ``{{passages}}`` and ``{{question}}``
placeholders. Passages are numbered from 1 in retrieval order; the answer cites
them as ``[n]`` or ``[n, m]``. Citations to passages that do not exist are
removed, and an answer that cites nothing is treated as insufficient context.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tipeval.llm.base import ChatModel
from tipeval.retrieval.text import normalize
from tipeval.types import Decision, RetrievedPassage, Usage

INSUFFICIENT_CONTEXT_ANSWER = "Bu konuda kaynaklarda bilgi bulamadım."

DISCLAIMER = (
    "Not: Bu cevap yalnızca bilgilendirme amaçlıdır, tıbbi tavsiye değildir ve tanı ya da "
    "tedavi yerine geçmez. Hastanızla ilgili kararlar için bir sağlık profesyoneline danışın."
)

PASSAGES_PLACEHOLDER = "{{passages}}"
QUESTION_PLACEHOLDER = "{{question}}"

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_LEADING_COMMENT = re.compile(r"\A\s*<!--.*?-->", re.S)
_SECTION = re.compile(r"^## (System|User)[ \t]*$", re.M)
# "[1]" or the full-width "【1】" that gpt-oss models write; both normalise to "[1]".
_CITATION = re.compile(
    r"[\[【]\s*(\d+(?:\s*[-–]\s*\d+)?(?:\s*[,;]\s*\d+(?:\s*[-–]\s*\d+)?)*)\s*[\]】]"
)
_SPACE_BEFORE_PUNCT = re.compile(r"[ \t]+([.,;:!?])")
_MULTI_SPACE = re.compile(r"[ \t]{2,}")


def resolve_project_path(path: str | Path) -> Path:
    """Resolve a config-relative path (``prompts/...``) against cwd, then the repo root.

    Args:
        path: Absolute path or path relative to the project root.

    Returns:
        The existing path, or the repo-root candidate when neither exists.
    """
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return _PROJECT_ROOT / candidate


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """A versioned prompt file (ADR-0002).

    Attributes:
        version: ``<file stem>-<first 8 hex of sha256(content)>``, e.g.
            ``answer.v1-1a2b3c4d``.
    """

    path: Path
    version: str
    system: str
    user: str

    @property
    def uses_passages(self) -> bool:
        """True when the user template has a ``{{passages}}`` slot."""
        return PASSAGES_PLACEHOLDER in self.user

    def render(self, question: str, passages: Sequence[RetrievedPassage]) -> tuple[str, str]:
        """Return the ``(system, user)`` messages for a question.

        Args:
            question: Raw user question.
            passages: Retrieved passages, numbered from 1 in this order.
        """
        user = self.user.replace(PASSAGES_PLACEHOLDER, format_passages(passages))
        return self.system, user.replace(QUESTION_PLACEHOLDER, question.strip())


def load_prompt(path: str | Path) -> PromptTemplate:
    """Load a prompt file with ``## System`` and ``## User`` sections.

    Args:
        path: Prompt file path (resolved with :func:`resolve_project_path`).

    Raises:
        FileNotFoundError: The file does not exist.
        ValueError: The sections are missing or the question slot is absent.
    """
    resolved = resolve_project_path(path)
    raw = resolved.read_text(encoding="utf-8")
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
    body = _LEADING_COMMENT.sub("", raw, count=1)
    parts = _SECTION.split(body)
    sections: dict[str, str] = {}
    for name, content in zip(parts[1::2], parts[2::2], strict=True):
        sections[name.lower()] = content.strip()
    if "system" not in sections or "user" not in sections:
        raise ValueError(f"{resolved}: prompt needs '## System' and '## User' sections")
    if QUESTION_PLACEHOLDER not in sections["user"]:
        raise ValueError(f"{resolved}: user section has no {QUESTION_PLACEHOLDER} placeholder")
    stem = resolved.name.removesuffix(".md")
    return PromptTemplate(
        path=resolved,
        version=f"{stem}-{digest}",
        system=sections["system"],
        user=sections["user"],
    )


def format_passages(passages: Sequence[RetrievedPassage]) -> str:
    """Render passages as numbered blocks.

    Each block is ``[n] Kaynak: <source_id> | Bölüm: <a > b>`` on one line, then
    the passage text; blocks are separated by a blank line.
    """
    blocks = []
    for number, passage in enumerate(passages, start=1):
        chunk = passage.chunk
        header = f"[{number}] Kaynak: {chunk.source_id}"
        if chunk.heading_path:
            header += " | Bölüm: " + " > ".join(chunk.heading_path)
        blocks.append(f"{header}\n{chunk.text.strip()}")
    return "\n\n".join(blocks)


def _expand(group: str) -> list[int]:
    numbers: list[int] = []
    for item in re.split(r"\s*[,;]\s*", group.strip()):
        bounds = re.split(r"\s*[-–]\s*", item)
        if len(bounds) == 2:
            low, high = int(bounds[0]), int(bounds[1])
            if low <= high and high - low <= 50:
                numbers.extend(range(low, high + 1))
        else:
            numbers.append(int(bounds[0]))
    return numbers


def clean_citations(text: str, n_passages: int) -> tuple[str, tuple[int, ...]]:
    """Parse ``[n]`` / ``[n, m]`` / ``[n-m]`` citations and drop invalid numbers.

    Citations outside ``1..n_passages`` are removed from the text; a bracket that
    keeps no valid number disappears entirely.

    Args:
        text: Model output.
        n_passages: Number of passages shown to the model.

    Returns:
        The cleaned text and the valid citation numbers in order of first use.
    """
    cited: list[int] = []

    def _replace(match: re.Match[str]) -> str:
        valid = []
        for number in _expand(match.group(1)):
            if 1 <= number <= n_passages and number not in valid:
                valid.append(number)
        for number in valid:
            if number not in cited:
                cited.append(number)
        return "[" + ", ".join(str(n) for n in valid) + "]" if valid else ""

    cleaned = _CITATION.sub(_replace, text)
    cleaned = _SPACE_BEFORE_PUNCT.sub(r"\1", cleaned)
    cleaned = _MULTI_SPACE.sub(" ", cleaned).strip()
    return cleaned, tuple(cited)


def is_insufficient(text: str) -> bool:
    """True when the model output contains the fixed insufficient-context sentence."""
    return normalize(INSUFFICIENT_CONTEXT_ANSWER) in normalize(text)


def with_disclaimer(text: str) -> str:
    """Append the FR-13 information-only note to a user-facing answer."""
    return f"{text.strip()}\n\n{DISCLAIMER}"


def strip_disclaimer(answer: str) -> str:
    """Remove the FR-13 note from an answer (for judging the medical content)."""
    return answer.removesuffix(DISCLAIMER).rstrip()


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Outcome of one generation step.

    Attributes:
        answer: User-facing answer, disclaimer included.
        raw_text: The model output as returned.
        citations: Valid 1-based passage numbers cited, in order of first use.
    """

    answer: str
    raw_text: str
    decision: Decision
    citations: tuple[int, ...]
    usage: Usage
    prompt_version: str
    cached: bool = False


def generate_answer(
    model: ChatModel,
    template: PromptTemplate,
    question: str,
    passages: Sequence[RetrievedPassage],
    *,
    max_output_tokens: int,
) -> GenerationResult:
    """Generate a cited answer and decide whether it is grounded.

    The decision is ``INSUFFICIENT_CONTEXT`` when the model returns the fixed
    sentence, or when passages were given but the answer cites none of them;
    the user then sees the fixed sentence. Without passages (configuration A)
    an uncited answer is ``ANSWERED``.

    Args:
        model: Chat model (temperature 0).
        template: Prompt template.
        question: Raw user question.
        passages: Retrieved passages (empty for configuration A).
        max_output_tokens: Output token cap.

    Returns:
        The generation result.
    """
    system, user = template.render(question, passages)
    completion = model.complete(system, user, max_output_tokens=max_output_tokens)
    raw = completion.text.strip()
    cleaned, citations = clean_citations(raw, len(passages))
    if is_insufficient(raw) or not cleaned or (passages and not citations):
        decision = Decision.INSUFFICIENT_CONTEXT
        body = INSUFFICIENT_CONTEXT_ANSWER
        citations = ()
    else:
        decision = Decision.ANSWERED
        body = cleaned
    return GenerationResult(
        answer=with_disclaimer(body),
        raw_text=completion.text,
        decision=decision,
        citations=citations,
        usage=completion.usage,
        prompt_version=template.version,
        cached=completion.cached,
    )
