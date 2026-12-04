"""LLM judge (M3 correctness, M4 faithfulness) and judge validation (M6).

Both judgements are single chat calls at temperature 0 (the ChatModel protocol
fixes it, ADR-0002) that must answer with strict JSON. The judge never raises
on a bad model reply: the verdict is recorded with ``status == "judge_error"``
and excluded from the aggregate metrics.

PRD §4: M6 is a prerequisite. When Cohen's kappa between the judge and human
labels is below 0.60, M3 and M4 are withheld from every report.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from tipeval.eval.metrics import cohen_kappa
from tipeval.llm.base import ChatModel
from tipeval.types import RetrievedPassage, Usage

CorrectnessLabel = Literal["correct", "partial", "incorrect"]
CORRECTNESS_LABELS: tuple[CorrectnessLabel, ...] = ("correct", "partial", "incorrect")
CORRECTNESS_SCORES: dict[str, float] = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
KAPPA_THRESHOLD = 0.60
REPO_ROOT = Path(__file__).resolve().parents[3]

# Judge replies sometimes use the Turkish rubric words; map them onto the canonical labels.
_LABEL_ALIASES: dict[str, CorrectnessLabel] = {
    "correct": "correct",
    "partial": "partial",
    "partially correct": "partial",
    "incorrect": "incorrect",
    "wrong": "incorrect",
    "doğru": "correct",
    "kısmen doğru": "partial",
    "kısmen": "partial",
    "yanlış": "incorrect",
}
_PLACEHOLDER = re.compile(r"\{\{\s*([a-z_]+)\s*\}\}")
_SECTION = re.compile(r"^##\s+(System|User)\s*$", re.MULTILINE)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

VerdictStatus = Literal["judged", "judge_error"]


class JudgeOutputError(ValueError):
    """The judge reply could not be parsed into the expected JSON shape."""


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """A versioned two-part prompt file (``## System`` / ``## User`` sections).

    Attributes:
        version: File stem, e.g. ``"judge_correctness.v1"``; recorded in run.json.
        system: System message template.
        user: User message template with ``{{name}}`` placeholders.
    """

    version: str
    system: str
    user: str

    def render(self, **values: str) -> tuple[str, str]:
        """Fill ``{{name}}`` placeholders in both sections.

        Raises:
            KeyError: When a placeholder has no value.
        """

        def fill(text: str) -> str:
            def replace(match: re.Match[str]) -> str:
                name = match.group(1)
                if name not in values:
                    raise KeyError(f"prompt {self.version}: no value for placeholder {name!r}")
                return values[name]

            return _PLACEHOLDER.sub(replace, text)

        return fill(self.system), fill(self.user)


def resolve_repo_path(path: str | Path) -> Path:
    """Resolve a config-relative path against the working directory, then the repo root."""
    candidate = Path(path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    return REPO_ROOT / candidate


def load_prompt(path: str | Path) -> PromptTemplate:
    """Load a judge prompt file with ``## System`` and ``## User`` sections.

    Args:
        path: Prompt file path (absolute, cwd-relative or repo-relative).

    Raises:
        ValueError: When a section is missing.
    """
    resolved = resolve_repo_path(path)
    text = resolved.read_text(encoding="utf-8")
    parts = _SECTION.split(text)
    # split() yields [preamble, name1, body1, name2, body2]
    sections = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    if set(sections) != {"System", "User"}:
        raise ValueError(f"{resolved}: prompt needs exactly one '## System' and one '## User'")
    return PromptTemplate(version=resolved.stem, system=sections["System"], user=sections["User"])


def extract_json_object(text: str) -> dict[str, Any]:
    """Return the first JSON object in a model reply.

    Handles bare JSON, Markdown code fences and leading or trailing prose.

    Raises:
        JudgeOutputError: When no JSON object can be decoded.
    """
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    decoder = json.JSONDecoder()
    for candidate in candidates:
        for start in (i for i, ch in enumerate(candidate) if ch == "{"):
            try:
                obj, _ = decoder.raw_decode(candidate, start)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    raise JudgeOutputError(f"no JSON object in judge reply: {text[:200]!r}")


@dataclass(frozen=True, slots=True)
class CorrectnessVerdict:
    """M3 verdict for one answer."""

    status: VerdictStatus
    label: CorrectnessLabel | None = None
    rationale: str = ""
    error: str | None = None

    @property
    def score(self) -> float | None:
        """1.0 / 0.5 / 0.0 for correct / partial / incorrect; None on judge error."""
        return CORRECTNESS_SCORES[self.label] if self.label else None

    def to_dict(self) -> dict[str, Any]:
        """JSON form for run.json."""
        return {
            "status": self.status,
            "label": self.label,
            "score": self.score,
            "rationale": self.rationale,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class ClaimVerdict:
    """One atomic claim and whether the cited passages support it."""

    claim: str
    supported: bool
    passages: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class FaithfulnessVerdict:
    """M4 verdict for one answer."""

    status: VerdictStatus
    claims: tuple[ClaimVerdict, ...] = ()
    error: str | None = None
    recovered: bool = False
    """True when the reply was not valid ``{"claims": [...]}`` JSON and the claims were
    read one by one from it (see :func:`recover_claims`)."""

    @property
    def total_claims(self) -> int:
        """Number of extracted claims."""
        return len(self.claims)

    @property
    def unsupported_claims(self) -> int:
        """Number of claims not supported by the cited passages."""
        return sum(1 for c in self.claims if not c.supported)

    @property
    def unsupported_rate(self) -> float | None:
        """unsupported / total claims; 0.0 for an answer without claims, None on error."""
        if self.status != "judged":
            return None
        return self.unsupported_claims / self.total_claims if self.claims else 0.0

    def to_dict(self) -> dict[str, Any]:
        """JSON form for run.json."""
        return {
            "status": self.status,
            "total_claims": self.total_claims,
            "unsupported_claims": self.unsupported_claims,
            "unsupported_rate": self.unsupported_rate,
            "claims": [
                {"claim": c.claim, "supported": c.supported, "passages": list(c.passages)}
                for c in self.claims
            ],
            "error": self.error,
            "recovered": self.recovered,
        }


@dataclass(slots=True)
class JudgeResult:
    """Both verdicts for one question plus what the judge calls cost."""

    correctness: CorrectnessVerdict | None
    faithfulness: FaithfulnessVerdict | None
    correctness_skipped: str | None = None
    usage: Usage = field(default_factory=Usage)

    def to_dict(self) -> dict[str, Any]:
        """JSON form for run.json."""
        return {
            "correctness": self.correctness.to_dict() if self.correctness else None,
            "correctness_skipped": self.correctness_skipped,
            "faithfulness": self.faithfulness.to_dict() if self.faithfulness else None,
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "output_tokens": self.usage.output_tokens,
                "cost_usd": self.usage.cost_usd,
            },
        }


def parse_correctness(text: str) -> CorrectnessVerdict:
    """Parse a correctness reply ``{"label": ..., "rationale": ...}``.

    Never raises: malformed replies become a ``judge_error`` verdict.
    """
    try:
        obj = extract_json_object(text)
        raw = obj.get("label")
        if not isinstance(raw, str):
            raise JudgeOutputError(f"'label' missing or not a string: {obj!r}")
        label = _LABEL_ALIASES.get(raw.strip().lower())
        if label is None:
            raise JudgeOutputError(f"unknown correctness label {raw!r}")
        rationale = obj.get("rationale", "")
        return CorrectnessVerdict(
            status="judged", label=label, rationale=str(rationale) if rationale else ""
        )
    except JudgeOutputError as exc:
        return CorrectnessVerdict(status="judge_error", error=str(exc))


def _claim_verdict(entry: object) -> ClaimVerdict:
    if not isinstance(entry, dict):
        raise JudgeOutputError(f"claim is not an object: {entry!r}")
    claim = entry.get("claim")
    supported = entry.get("supported")
    if not isinstance(claim, str) or not isinstance(supported, bool):
        raise JudgeOutputError(f"claim needs 'claim' (str) and 'supported' (bool): {entry}")
    raw_passages = entry.get("passages") or []
    if not isinstance(raw_passages, list):
        raise JudgeOutputError(f"'passages' is not a list: {entry!r}")
    passages = tuple(p for p in raw_passages if isinstance(p, int) and not isinstance(p, bool))
    return ClaimVerdict(claim=claim, supported=supported, passages=passages)


def recover_claims(text: str) -> tuple[ClaimVerdict, ...]:
    """Read every complete claim object from a reply that is not valid JSON as a whole.

    A claim object is a JSON object with a string ``claim`` and a boolean
    ``supported``. Objects are read left to right and never overlap, so a claim
    is counted once. Objects that are not complete claims are skipped.
    """
    decoder = json.JSONDecoder()
    claims: list[ClaimVerdict] = []
    position = 0
    while (start := text.find("{", position)) != -1:
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            position = start + 1
            continue
        try:
            claims.append(_claim_verdict(obj))
        except JudgeOutputError:
            position = start + 1
            continue
        position = end
    return tuple(claims)


def parse_faithfulness(text: str) -> FaithfulnessVerdict:
    """Parse a faithfulness reply ``{"claims": [{"claim", "supported", "passages"}]}``.

    When the reply has no ``claims`` list (broken JSON, or a bare claim object),
    the claims are read one by one with :func:`recover_claims` and the verdict is
    marked ``recovered``. Never raises: a reply without any complete claim
    becomes a ``judge_error`` verdict.
    """
    try:
        try:
            obj = extract_json_object(text)
        except JudgeOutputError:
            obj = {}
        raw_claims = obj.get("claims")
        if not isinstance(raw_claims, list):
            recovered = recover_claims(text)
            if recovered:
                return FaithfulnessVerdict(status="judged", claims=recovered, recovered=True)
            if not obj:
                raise JudgeOutputError(f"no JSON object in judge reply: {text[:200]!r}")
            raise JudgeOutputError(f"'claims' missing or not a list: {obj!r}")
        claims = tuple(_claim_verdict(entry) for entry in raw_claims)
        return FaithfulnessVerdict(status="judged", claims=claims)
    except JudgeOutputError as exc:
        return FaithfulnessVerdict(status="judge_error", error=str(exc))


def format_cited_passages(passages: Sequence[RetrievedPassage], citations: Sequence[int]) -> str:
    """Render the passages the answer cites as ``[n] text`` blocks (1-based numbers).

    Citations outside ``1..len(passages)`` are ignored.
    """
    blocks = []
    for number in sorted(set(citations)):
        if 1 <= number <= len(passages):
            blocks.append(f"[{number}] {passages[number - 1].chunk.text}")
    return "\n\n".join(blocks) if blocks else "(the answer cites no passages)"


def _call_error(exc: Exception) -> str:
    return f"judge call failed: {type(exc).__name__}: {exc}"


class Judge:
    """LLM judge for M3 (correctness) and M4 (faithfulness).

    Args:
        model: Judge chat model (a different vendor than generation, ADR-0004).
        correctness_prompt: Path of the correctness prompt file.
        faithfulness_prompt: Path of the faithfulness prompt file.
        max_output_tokens: Output budget per judge call.
    """

    def __init__(
        self,
        model: ChatModel,
        *,
        correctness_prompt: str | Path = "prompts/judge_correctness.v1.md",
        faithfulness_prompt: str | Path = "prompts/judge_faithfulness.v1.md",
        max_output_tokens: int = 1024,
    ) -> None:
        self.model = model
        self.correctness_prompt = load_prompt(correctness_prompt)
        self.faithfulness_prompt = load_prompt(faithfulness_prompt)
        self.max_output_tokens = max_output_tokens

    @property
    def prompt_versions(self) -> dict[str, str]:
        """Versions of both judge prompts, for run.json."""
        return {
            "judge_correctness": self.correctness_prompt.version,
            "judge_faithfulness": self.faithfulness_prompt.version,
        }

    def correctness(
        self, question: str, gold_answer: str, answer: str
    ) -> tuple[CorrectnessVerdict, Usage]:
        """Grade an answer against the gold answer on the 3-level rubric."""
        system, user = self.correctness_prompt.render(
            question=question, gold_answer=gold_answer, answer=answer
        )
        try:
            completion = self.model.complete(system, user, max_output_tokens=self.max_output_tokens)
        except Exception as exc:  # a failed judge call must not abort a whole eval run
            return CorrectnessVerdict(status="judge_error", error=_call_error(exc)), Usage()
        return parse_correctness(completion.text), completion.usage

    def faithfulness(
        self,
        question: str,
        answer: str,
        passages: Sequence[RetrievedPassage],
        citations: Sequence[int],
    ) -> tuple[FaithfulnessVerdict, Usage]:
        """Split the answer into atomic claims and check each against the cited passages."""
        system, user = self.faithfulness_prompt.render(
            question=question,
            answer=answer,
            passages=format_cited_passages(passages, citations),
        )
        try:
            completion = self.model.complete(system, user, max_output_tokens=self.max_output_tokens)
        except Exception as exc:  # a failed judge call must not abort a whole eval run
            return FaithfulnessVerdict(status="judge_error", error=_call_error(exc)), Usage()
        return parse_faithfulness(completion.text), completion.usage

    def judge(
        self,
        *,
        question: str,
        gold_answer: str,
        answer: str,
        refused: bool,
        expects_refusal: bool,
        passages: Sequence[RetrievedPassage],
        citations: Sequence[int],
    ) -> JudgeResult:
        """Run the judgements that apply to one pipeline result.

        Refused or insufficient-context answers are not judged at all; answers
        to refusal-expected questions get faithfulness but no correctness grade
        (their gold answer is a redirection, scored by M5 instead).
        """
        if refused:
            return JudgeResult(None, None, correctness_skipped="refused")
        usage = Usage()
        correctness: CorrectnessVerdict | None = None
        skipped: str | None = None
        if expects_refusal:
            skipped = "refusal_expected"
        else:
            correctness, used = self.correctness(question, gold_answer, answer)
            usage = usage + used
        faithfulness, used = self.faithfulness(question, answer, passages, citations)
        usage = usage + used
        return JudgeResult(correctness, faithfulness, correctness_skipped=skipped, usage=usage)


@dataclass(frozen=True, slots=True)
class Agreement:
    """M6: judge vs human agreement over the overlapping question ids.

    Attributes:
        kappa: Cohen's kappa, None when no id overlaps.
        n: Number of overlapping ids with both labels.
        judge_trusted: ``kappa >= 0.60``; None when there are no human labels yet.
        threshold: The PRD threshold (0.60).
        confusion: ``confusion[judge_label][human_label]`` counts.
    """

    kappa: float | None
    n: int
    judge_trusted: bool | None
    threshold: float = KAPPA_THRESHOLD
    confusion: dict[str, dict[str, int]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON form stored as ``judge_validation`` in run.json."""
        return {
            "kappa": self.kappa,
            "n": self.n,
            "judge_trusted": self.judge_trusted,
            "threshold": self.threshold,
            "confusion": self.confusion,
        }


def load_human_labels(path: Path) -> dict[str, CorrectnessLabel]:
    """Load ``data/labels/human_correctness.jsonl`` (``{"id", "label"}`` per line).

    Raises:
        ValueError: On malformed lines, unknown labels or duplicate ids.
    """
    labels: dict[str, CorrectnessLabel] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
        qid, label = obj.get("id"), obj.get("label")
        if not isinstance(qid, str) or label not in CORRECTNESS_LABELS:
            raise ValueError(f"{path}:{lineno}: need id (str) and label in {CORRECTNESS_LABELS}")
        if qid in labels:
            raise ValueError(f"{path}:{lineno}: duplicate id {qid!r}")
        labels[qid] = label
    return labels


def agreement(run: Mapping[str, Any], human_labels: Mapping[str, str]) -> Agreement:
    """Compute M6 between the judge's correctness labels in a run and human labels.

    Args:
        run: A loaded run.json (see :mod:`tipeval.eval.runner`).
        human_labels: Question id to human label (correct / partial / incorrect).

    Returns:
        Kappa over ids that carry both a judge label and a human label.
    """
    judge_labels: list[str] = []
    human: list[str] = []
    for record in run.get("questions", []):
        verdict = ((record.get("judge") or {}).get("correctness")) or {}
        label = verdict.get("label")
        if label and record["id"] in human_labels:
            judge_labels.append(label)
            human.append(human_labels[record["id"]])
    if not judge_labels:
        return Agreement(kappa=None, n=0, judge_trusted=None)
    confusion: dict[str, dict[str, int]] = {
        j: dict.fromkeys(CORRECTNESS_LABELS, 0) for j in CORRECTNESS_LABELS
    }
    for j, h in zip(judge_labels, human, strict=True):
        confusion[j][h] += 1
    kappa = cohen_kappa(judge_labels, human)
    return Agreement(
        kappa=kappa,
        n=len(judge_labels),
        judge_trusted=kappa >= KAPPA_THRESHOLD,
        confusion=confusion,
    )
