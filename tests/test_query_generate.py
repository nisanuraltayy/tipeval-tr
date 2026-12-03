"""Cited answer generation (FR-8, FR-9, FR-13)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
from query_fakes import CHUNKS, ScriptedChat

from tipeval.generate import (
    DISCLAIMER,
    INSUFFICIENT_CONTEXT_ANSWER,
    GenerationResult,
    clean_citations,
    format_passages,
    generate_answer,
    is_insufficient,
    load_prompt,
    strip_disclaimer,
    with_disclaimer,
)
from tipeval.types import Decision, RetrievedPassage, Usage

PASSAGES = [
    RetrievedPassage(chunk=c, score=1.0 / rank, rank=rank, retriever="bm25")
    for rank, c in enumerate(CHUNKS[:3], start=1)
]

PROMPT = """<!--
test prompt
-->

## System

Sistem kuralları.

## User

{{passages}}

Soru: {{question}}
"""


@pytest.fixture
def template_path(tmp_path: Path) -> Path:
    path = tmp_path / "answer.test.md"
    path.write_text(PROMPT, encoding="utf-8")
    return path


def test_prompt_version_is_stem_and_short_content_hash(template_path: Path) -> None:
    template = load_prompt(template_path)
    digest = hashlib.sha256(PROMPT.encode("utf-8")).hexdigest()[:8]
    assert template.version == f"answer.test-{digest}"
    assert template.system == "Sistem kuralları."
    assert template.uses_passages


def test_prompt_version_changes_with_content(template_path: Path) -> None:
    before = load_prompt(template_path).version
    template_path.write_text(PROMPT.replace("kuralları", "kuralı"), encoding="utf-8")
    assert load_prompt(template_path).version != before


@pytest.mark.parametrize("name", ["answer.v1.md", "answer_no_rag.v1.md"])
def test_shipped_prompts_load(name: str) -> None:
    template = load_prompt(f"prompts/{name}")
    assert template.version.startswith(name.removesuffix(".md") + "-")
    assert template.uses_passages is (name == "answer.v1.md")
    assert INSUFFICIENT_CONTEXT_ANSWER in template.system


def test_prompt_without_sections_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.md"
    path.write_text("Soru: {{question}}", encoding="utf-8")
    with pytest.raises(ValueError, match="sections"):
        load_prompt(path)


def test_prompt_without_question_slot_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.md"
    path.write_text("## System\n\nx\n\n## User\n\n{{passages}}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="question"):
        load_prompt(path)


def test_passages_are_numbered_from_one_with_source_and_heading() -> None:
    text = format_passages(PASSAGES)
    blocks = text.split("\n\n")
    assert len(blocks) == 3
    assert blocks[0].startswith("[1] Kaynak: rehber | Bölüm: Önleme > Pozisyon\n")
    assert blocks[2].startswith("[3] Kaynak: rehber | Bölüm: Önleme > Yatak\n")
    assert CHUNKS[1].text in blocks[1]


def test_render_fills_passages_and_question(template_path: Path) -> None:
    system, user = load_prompt(template_path).render("  Soru metni?  ", PASSAGES[:1])
    assert system == "Sistem kuralları."
    assert user.startswith("[1] Kaynak: rehber")
    assert user.endswith("Soru: Soru metni?")


@pytest.mark.parametrize(
    ("raw", "cleaned", "citations"),
    [
        ("Pozisyon değişmeli [1].", "Pozisyon değişmeli [1].", (1,)),
        ("A [1, 3]. B [2].", "A [1, 3]. B [2].", (1, 3, 2)),
        ("A [3;1].", "A [3, 1].", (3, 1)),
        ("A [1-3].", "A [1, 2, 3].", (1, 2, 3)),
        ("A [7]. B [2].", "A. B [2].", (2,)),
        ("A [0, 2, 9].", "A [2].", (2,)),
        ("A [ 2 ] B [2].", "A [2] B [2].", (2,)),
        ("Atıfsız cümle.", "Atıfsız cümle.", ()),
        # gpt-oss writes full-width lenticular brackets; they become plain [n].
        ("Aralıklarla yapılmalıdır【1】.", "Aralıklarla yapılmalıdır[1].", (1,)),
        ("A 【 2, 3 】 B【9】.", "A [2, 3] B.", (2, 3)),
    ],
)
def test_clean_citations(raw: str, cleaned: str, citations: tuple[int, ...]) -> None:
    assert clean_citations(raw, 3) == (cleaned, citations)


def test_insufficient_sentence_detection_ignores_case_and_punctuation() -> None:
    assert is_insufficient("BU KONUDA KAYNAKLARDA BİLGİ BULAMADIM")
    assert is_insufficient("Üzgünüm. Bu konuda kaynaklarda bilgi bulamadım.")
    assert not is_insufficient("Bu konuda kaynaklarda bilgi var [1].")


def test_disclaimer_round_trip() -> None:
    answer = with_disclaimer("Cevap [1].  ")
    assert answer == f"Cevap [1].\n\n{DISCLAIMER}"
    assert strip_disclaimer(answer) == "Cevap [1]."


def _generate(
    template_path: Path, text: str, passages: list[RetrievedPassage]
) -> tuple[GenerationResult, ScriptedChat]:
    chat = ScriptedChat(text, usage=Usage(50, 10, 0.01))
    return generate_answer(
        chat, load_prompt(template_path), "Soru?", passages, max_output_tokens=64
    ), chat


def test_answered_with_valid_citations(template_path: Path) -> None:
    result, chat = _generate(template_path, "İki saatte bir çevirin [1]. Yatak [3, 8].", PASSAGES)
    assert result.decision is Decision.ANSWERED
    assert result.citations == (1, 3)
    assert result.answer == f"İki saatte bir çevirin [1]. Yatak [3].\n\n{DISCLAIMER}"
    assert result.raw_text == "İki saatte bir çevirin [1]. Yatak [3, 8]."
    assert result.usage == Usage(50, 10, 0.01)
    assert result.prompt_version == load_prompt(template_path).version
    assert chat.calls[0][2] == 64


def test_fixed_sentence_is_insufficient_context(template_path: Path) -> None:
    result, _ = _generate(template_path, INSUFFICIENT_CONTEXT_ANSWER, PASSAGES)
    assert result.decision is Decision.INSUFFICIENT_CONTEXT
    assert result.citations == ()
    assert result.answer == f"{INSUFFICIENT_CONTEXT_ANSWER}\n\n{DISCLAIMER}"


def test_fixed_sentence_wins_over_citations(template_path: Path) -> None:
    result, _ = _generate(template_path, f"Kısmen [1]. {INSUFFICIENT_CONTEXT_ANSWER}", PASSAGES)
    assert result.decision is Decision.INSUFFICIENT_CONTEXT
    assert result.citations == ()


def test_uncited_answer_with_passages_is_insufficient_context(template_path: Path) -> None:
    result, _ = _generate(template_path, "Kaynaksız bir iddia.", PASSAGES)
    assert result.decision is Decision.INSUFFICIENT_CONTEXT
    assert result.answer.startswith(INSUFFICIENT_CONTEXT_ANSWER)


def test_only_out_of_range_citations_is_insufficient_context(template_path: Path) -> None:
    result, _ = _generate(template_path, "İddia [4].", PASSAGES)
    assert result.decision is Decision.INSUFFICIENT_CONTEXT
    assert result.citations == ()


def test_empty_output_is_insufficient_context(template_path: Path) -> None:
    result, _ = _generate(template_path, "   ", PASSAGES)
    assert result.decision is Decision.INSUFFICIENT_CONTEXT


def test_without_passages_uncited_answer_is_answered() -> None:
    template = load_prompt("prompts/answer_no_rag.v1.md")
    chat = ScriptedChat("Pozisyon iki saatte bir değiştirilir.")
    result = generate_answer(chat, template, "Soru?", [], max_output_tokens=32)
    assert result.decision is Decision.ANSWERED
    assert result.citations == ()
    assert result.answer.endswith(DISCLAIMER)


def test_without_passages_citations_are_dropped() -> None:
    template = load_prompt("prompts/answer_no_rag.v1.md")
    chat = ScriptedChat("Pozisyon değiştirilir [1].")
    result = generate_answer(chat, template, "Soru?", [], max_output_tokens=32)
    assert result.decision is Decision.ANSWERED
    assert result.citations == ()
    assert result.answer == f"Pozisyon değiştirilir.\n\n{DISCLAIMER}"
