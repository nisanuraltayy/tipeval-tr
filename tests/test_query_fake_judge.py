"""The fake chat model as a judge, driven through the real ``tipeval.eval.judge``."""

from __future__ import annotations

import json

import pytest
from query_fakes import CHUNKS, INDEX_VERSION, InMemoryStore, config

from tipeval.config import ChatModelSpec
from tipeval.eval.judge import Judge
from tipeval.generate import DISCLAIMER, with_disclaimer
from tipeval.llm.fake import FakeChatModel
from tipeval.pipeline import build_pipeline
from tipeval.types import RetrievedPassage

GOLD = "Hastanın pozisyonu en az iki saatte bir değiştirilmelidir."
QUESTION = "Hastanın pozisyonu ne sıklıkla değiştirilmeli?"
PASSAGES = [
    RetrievedPassage(chunk=c, score=1.0, rank=rank, retriever="bm25")
    for rank, c in enumerate(CHUNKS, start=1)
]


@pytest.fixture
def judge() -> Judge:
    return Judge(FakeChatModel(ChatModelSpec(kind="fake", vendor="fake-judge", model="fake-judge")))


@pytest.mark.parametrize(
    ("answer", "label"),
    [
        (with_disclaimer("Hastanın pozisyonunu en az iki saatte bir değiştirin [1]."), "correct"),
        ("Pozisyonu iki saatte bir değiştirin.", "partial"),
        (with_disclaimer("Hastanın pozisyonu değiştirilmeli [1]."), "partial"),
        (with_disclaimer("Cilt kuru tutulmalıdır [2]."), "incorrect"),
    ],
)
def test_correctness_labels_by_gold_overlap(judge: Judge, answer: str, label: str) -> None:
    verdict, usage = judge.correctness(QUESTION, GOLD, answer)
    assert verdict.status == "judged"
    assert verdict.label == label
    assert verdict.rationale.startswith("Fake judge:")
    assert usage.input_tokens > 0
    assert usage.output_tokens > 0


def test_disclaimer_does_not_count_towards_correctness(judge: Judge) -> None:
    verdict, _ = judge.correctness(QUESTION, DISCLAIMER, with_disclaimer("Cilt kuru tutulmalı."))
    assert verdict.label == "incorrect"


def test_faithfulness_supported_and_unsupported_claims(judge: Judge) -> None:
    answer = with_disclaimer(
        "Hastanın pozisyonu iki saatte bir değiştirilmelidir [1]. "
        "Cilt her gün kontrol edilmelidir [2]. "
        "Günde üç litre kahve içilmelidir [1]."
    )
    verdict, usage = judge.faithfulness(QUESTION, answer, PASSAGES, [1, 2])
    assert verdict.status == "judged"
    assert [c.claim for c in verdict.claims] == [
        "Hastanın pozisyonu iki saatte bir değiştirilmelidir.",
        "Cilt her gün kontrol edilmelidir.",
        "Günde üç litre kahve içilmelidir.",
    ]
    assert [c.supported for c in verdict.claims] == [True, True, False]
    assert verdict.claims[0].passages == (1,)
    assert verdict.claims[1].passages == (2,)
    assert verdict.claims[2].passages == ()
    assert verdict.unsupported_rate == pytest.approx(1 / 3)
    assert usage.output_tokens > 0


def test_faithfulness_only_uses_cited_passages(judge: Judge) -> None:
    answer = "Basınç dağıtan havalı yatak bası yarası riskini azaltır [1]."
    cited_one, _ = judge.faithfulness(QUESTION, answer, PASSAGES, [1])
    cited_three, _ = judge.faithfulness(QUESTION, answer, PASSAGES, [3])
    assert [c.supported for c in cited_one.claims] == [False]
    assert [c.supported for c in cited_three.claims] == [True]
    assert cited_three.claims[0].passages == (3,)


def test_faithfulness_without_claims(judge: Judge) -> None:
    verdict, _ = judge.faithfulness(QUESTION, with_disclaimer("[1]"), PASSAGES, [])
    assert verdict.status == "judged"
    assert verdict.claims == ()
    assert verdict.unsupported_rate == 0.0


def test_judge_replies_are_strict_json() -> None:
    model = FakeChatModel(ChatModelSpec(kind="fake", model="fake-judge"))
    judge = Judge(model)
    system, user = judge.correctness_prompt.render(question=QUESTION, gold_answer=GOLD, answer=GOLD)
    reply = model.complete(system, user, max_output_tokens=1).text
    assert json.loads(reply)["label"] == "correct"


def test_end_to_end_generation_then_judging_with_fakes(judge: Judge) -> None:
    pipeline = build_pipeline(
        config("hybrid", rerank=True), store=InMemoryStore(CHUNKS), index_version=None, cache=None
    )
    result = pipeline.answer(QUESTION)
    assert result.index_version == INDEX_VERSION
    judged = judge.judge(
        question=QUESTION,
        gold_answer=GOLD,
        answer=result.answer,
        refused=result.decision.is_refusal,
        expects_refusal=False,
        passages=result.passages,
        citations=result.citations,
    )
    assert judged.correctness is not None and judged.correctness.label == "correct"
    assert judged.faithfulness is not None and judged.faithfulness.status == "judged"
    assert judged.faithfulness.total_claims == 1
    assert judged.faithfulness.unsupported_claims == 0


def test_generation_behaviour_is_unchanged() -> None:
    model = FakeChatModel(ChatModelSpec(kind="fake", model="fake-extractive"))
    user = "Kaynak pasajlar:\n\n[1] Kaynak: a\nBirinci cümle. İkinci.\n\nSoru: x?"
    assert model.complete("s", user, max_output_tokens=50).text == "Birinci cümle. [1]"
    assert model.complete("s", "Soru: x?", max_output_tokens=50).text.startswith("Bu konuda")
