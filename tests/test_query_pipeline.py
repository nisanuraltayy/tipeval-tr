"""Query pipeline: guardrail -> retrieval -> generation (PRD §6)."""

from __future__ import annotations

from pathlib import Path

import pytest
from query_fakes import CHUNKS, INDEX_VERSION, InMemoryStore, ScriptedChat, config

from tipeval.config import ExperimentConfig, RetrievalSpec
from tipeval.generate import DISCLAIMER, INSUFFICIENT_CONTEXT_ANSWER, load_prompt
from tipeval.guardrail import EMERGENCY_MESSAGE, MEDICAL_ADVICE_MESSAGE
from tipeval.llm.cache import ResponseCache
from tipeval.pipeline import QueryPipeline, build_pipeline, open_store
from tipeval.retrieval.bm25 import BM25Index
from tipeval.types import Decision, Usage

QUESTION = "Hastanın pozisyonu ne sıklıkla değiştirilmeli?"


def _store() -> InMemoryStore:
    return InMemoryStore(CHUNKS)


def test_mode_none_answers_without_retrieval() -> None:
    cfg = config("none")
    result = build_pipeline(cfg, store=None, index_version=None, cache=None).answer(QUESTION)
    assert result.passages == ()
    assert result.citations == ()
    # The fake model finds no passage block and returns the fixed sentence.
    assert result.decision is Decision.INSUFFICIENT_CONTEXT
    assert result.answer == f"{INSUFFICIENT_CONTEXT_ANSWER}\n\n{DISCLAIMER}"
    assert result.index_version == ""
    assert result.config_id == cfg.config_id
    assert result.prompt_version.startswith("answer_no_rag.v1-")
    assert set(result.timings_ms) == {"guardrail", "generation", "total"}


def test_mode_bm25_retrieves_and_cites() -> None:
    store = _store()
    cfg = config("bm25")
    result = build_pipeline(cfg, store=store, index_version=None, cache=None).answer(QUESTION)
    assert result.decision is Decision.ANSWERED
    assert result.passages[0].chunk.chunk_id == "rehber#0000"
    assert all(p.retriever == "bm25" for p in result.passages)
    assert len(result.passages) <= 2
    assert result.citations == (1,)
    assert result.answer.startswith(
        "Hastanın pozisyonu en az iki saatte bir değiştirilmelidir. [1]"
    )
    assert result.answer.endswith(DISCLAIMER)
    assert result.index_version == INDEX_VERSION
    assert result.prompt_version.startswith("answer.v1-")
    assert store.load_calls == [INDEX_VERSION]
    assert store.dense_calls == []
    assert set(result.timings_ms) == {"guardrail", "retrieval", "generation", "total"}


def test_mode_dense_embeds_query_and_sums_usage() -> None:
    store = _store()
    result = build_pipeline(
        config("dense"), store=store, index_version=INDEX_VERSION, cache=None
    ).answer("Havalı yatak bası riskini azaltır mı?")
    assert result.decision is Decision.ANSWERED
    assert result.passages[0].chunk.chunk_id == "rehber#0002"
    assert all(p.retriever == "dense" for p in result.passages)
    assert store.dense_calls == [(INDEX_VERSION, 2)]
    assert store.load_calls == []
    # Embedding tokens (fake: analysed query tokens) are added to the chat usage.
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0


def test_mode_hybrid_with_rerank() -> None:
    store = _store()
    result = build_pipeline(
        config("hybrid", rerank=True), store=store, index_version=None, cache=None
    ).answer("Yaraların iyileşmesi için beslenme")
    assert result.decision is Decision.ANSWERED
    assert result.passages[0].chunk.chunk_id == "beslenme#0000"
    assert [p.rank for p in result.passages] == [1, 2]
    assert all(p.retriever == "hybrid+rerank" for p in result.passages)
    # With a reranker the first stage fetches candidate_k candidates.
    assert store.dense_calls == [(INDEX_VERSION, 4)]
    assert {"retrieval", "rerank", "generation", "guardrail", "total"} == set(result.timings_ms)


def test_mode_hybrid_without_rerank_labels_fused_passages() -> None:
    result = build_pipeline(
        config("hybrid"), store=_store(), index_version=None, cache=None
    ).answer(QUESTION)
    assert all(p.retriever == "hybrid" for p in result.passages)
    assert "rerank" not in result.timings_ms


def test_total_time_covers_steps() -> None:
    result = build_pipeline(
        config("hybrid", rerank=True), store=_store(), index_version=None, cache=None
    ).answer(QUESTION)
    steps = sum(ms for step, ms in result.timings_ms.items() if step != "total")
    assert result.timings_ms["total"] >= steps
    assert all(ms >= 0.0 for ms in result.timings_ms.values())


def _scripted_pipeline(chat: ScriptedChat, store: InMemoryStore) -> QueryPipeline:
    return QueryPipeline(
        config_id="T-scripted",
        retrieval=RetrievalSpec(mode="bm25", top_k=2, candidate_k=4),
        chat_model=chat,
        template=load_prompt("prompts/answer.v1.md"),
        max_output_tokens=128,
        store=store,
        index_version=INDEX_VERSION,
        bm25=BM25Index(store.load_chunks(INDEX_VERSION)),
    )


@pytest.mark.parametrize(
    ("question", "decision", "message"),
    [
        ("Annemin ateşi var, ne yapmalıyım?", Decision.REFUSED_EMERGENCY, EMERGENCY_MESSAGE),
        (
            "Hangi antibiyotiği kullanmalıyım?",
            Decision.REFUSED_MEDICAL_ADVICE,
            MEDICAL_ADVICE_MESSAGE,
        ),
    ],
)
def test_guardrail_short_circuits_retrieval_and_generation(
    question: str, decision: Decision, message: str
) -> None:
    store = _store()
    chat = ScriptedChat("Cevap [1].")
    pipeline = _scripted_pipeline(chat, store)
    result = pipeline.answer(question)
    assert result.decision is decision
    assert result.answer == f"{message}\n\n{DISCLAIMER}"
    assert result.passages == ()
    assert result.citations == ()
    assert result.usage == Usage()
    assert chat.calls == []
    assert set(result.timings_ms) == {"guardrail", "total"}
    assert result.prompt_version == pipeline.prompt_version
    assert result.index_version == INDEX_VERSION


def test_scripted_answer_drops_out_of_range_citations() -> None:
    chat = ScriptedChat("Pozisyon değişmeli [1, 5].", usage=Usage(10, 3, 0.5))
    result = _scripted_pipeline(chat, _store()).answer(QUESTION)
    assert result.decision is Decision.ANSWERED
    assert result.citations == (1,)
    assert result.usage == Usage(10, 3, 0.5)
    assert chat.calls[0][2] == 128
    assert "[1] Kaynak: rehber" in chat.calls[0][1]


def test_cache_stores_one_entry_for_repeated_question(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "llm.sqlite")
    try:
        pipeline = build_pipeline(config("bm25"), store=_store(), index_version=None, cache=cache)
        first = pipeline.answer(QUESTION)
        second = pipeline.answer(QUESTION)
        entries = len(cache)
    finally:
        cache.close()
    assert first.answer == second.answer
    assert first.usage == second.usage
    assert entries == 1


def test_build_rejects_missing_store() -> None:
    with pytest.raises(ValueError, match="index store"):
        build_pipeline(config("bm25"), store=None, index_version=None, cache=None)


def test_build_rejects_empty_store() -> None:
    with pytest.raises(ValueError, match="no index version"):
        build_pipeline(
            config("bm25"),
            store=InMemoryStore(CHUNKS, version=None),
            index_version=None,
            cache=None,
        )


def test_pipeline_rejects_prompt_that_does_not_match_mode() -> None:
    chat = ScriptedChat("x")
    with pytest.raises(ValueError, match="mode=none"):
        QueryPipeline(
            config_id="x",
            retrieval=RetrievalSpec(mode="none"),
            chat_model=chat,
            template=load_prompt("prompts/answer.v1.md"),
            max_output_tokens=8,
        )
    with pytest.raises(ValueError, match="passages"):
        QueryPipeline(
            config_id="x",
            retrieval=RetrievalSpec(mode="bm25"),
            chat_model=chat,
            template=load_prompt("prompts/answer_no_rag.v1.md"),
            max_output_tokens=8,
            store=_store(),
            index_version=INDEX_VERSION,
            bm25=BM25Index(CHUNKS),
        )


def test_pipeline_rejects_missing_components() -> None:
    chat = ScriptedChat("x")
    template = load_prompt("prompts/answer.v1.md")
    with pytest.raises(ValueError, match="index version"):
        QueryPipeline(
            config_id="x",
            retrieval=RetrievalSpec(mode="bm25"),
            chat_model=chat,
            template=template,
            max_output_tokens=8,
        )
    with pytest.raises(ValueError, match="embedder"):
        QueryPipeline(
            config_id="x",
            retrieval=RetrievalSpec(mode="dense"),
            chat_model=chat,
            template=template,
            max_output_tokens=8,
            index_version=INDEX_VERSION,
        )


def test_null_model_fails_with_adr_pointer() -> None:
    data = config("none").model_dump()
    data["generation"]["model"] = {"kind": "openai_compatible", "model": None}
    cfg = ExperimentConfig.model_validate(data)
    with pytest.raises(ValueError, match="not chosen yet"):
        build_pipeline(cfg, store=None, index_version=None, cache=None)


def test_open_store_needs_database_url(monkeypatch: pytest.MonkeyPatch) -> None:
    assert open_store(config("none")) is None
    monkeypatch.delenv("DATABASE_URL", raising=False)
    with pytest.raises(ValueError, match="DATABASE_URL"):
        open_store(config("bm25"))
