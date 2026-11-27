"""Query pipeline: guardrail -> retrieval -> generation (PRD §6).

The eval harness calls :meth:`QueryPipeline.answer` as a plain function, so the
demo and the measurement run exactly the same code.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from tipeval import guardrail
from tipeval.config import ExperimentConfig, RetrievalSpec
from tipeval.generate import PromptTemplate, generate_answer, load_prompt, with_disclaimer
from tipeval.llm.base import ChatModel, Embedder, Reranker
from tipeval.llm.cache import ResponseCache
from tipeval.llm.factory import make_chat_model, make_embedder, make_reranker
from tipeval.retrieval.bm25 import BM25Index
from tipeval.retrieval.dense import dense_search, embed_query
from tipeval.retrieval.hybrid import hybrid_search, rerank
from tipeval.telemetry import span
from tipeval.types import Chunk, PipelineResult, RetrievedPassage, Usage

if TYPE_CHECKING:
    from tipeval.index.store import IndexStore

DATABASE_URL_ENV = "DATABASE_URL"


class QueryStore(Protocol):
    """The ``IndexStore`` methods the query pipeline uses."""

    def latest_version(self) -> str | None:
        """Return the newest index version, or None."""
        ...

    def load_chunks(self, index_version: str) -> list[Chunk]:
        """Return all chunks of a version, ordered by chunk id."""
        ...

    def dense_search(
        self, index_version: str, query_vector: Sequence[float], k: int
    ) -> list[tuple[Chunk, float]]:
        """Return ``(chunk, cosine similarity)`` pairs, best first."""
        ...


class QueryPipeline:
    """One configured query pipeline; thread-safe after construction."""

    def __init__(
        self,
        *,
        config_id: str,
        retrieval: RetrievalSpec,
        chat_model: ChatModel,
        template: PromptTemplate,
        max_output_tokens: int,
        store: QueryStore | None = None,
        index_version: str = "",
        bm25: BM25Index | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        """Assemble a pipeline from ready components (see :func:`build_pipeline`).

        Raises:
            ValueError: A component the retrieval mode needs is missing, or the
                prompt does not match the mode.
        """
        mode = retrieval.mode
        if mode != "none" and not index_version:
            raise ValueError(f"retrieval.mode={mode} needs an index version")
        if mode in ("bm25", "hybrid") and bm25 is None:
            raise ValueError(f"retrieval.mode={mode} needs a BM25 index")
        if mode in ("dense", "hybrid") and (embedder is None or store is None):
            raise ValueError(f"retrieval.mode={mode} needs an embedder and an index store")
        if mode == "none" and template.uses_passages:
            raise ValueError(
                f"retrieval.mode=none needs a prompt without passages "
                f"(e.g. prompts/answer_no_rag.v1.md), got {template.path.name}"
            )
        if mode != "none" and not template.uses_passages:
            raise ValueError(f"{template.path.name} has no {{{{passages}}}} slot for mode={mode}")
        self.config_id = config_id
        self.retrieval = retrieval
        self.chat_model = chat_model
        self.template = template
        self.max_output_tokens = max_output_tokens
        self.store = store
        self.index_version = index_version
        self.bm25 = bm25
        self.embedder = embedder
        self.reranker = reranker

    @property
    def prompt_version(self) -> str:
        """Version string of the prompt file in use."""
        return self.template.version

    def _first_stage(self, question: str, k: int) -> tuple[list[RetrievedPassage], Usage]:
        mode = self.retrieval.mode
        if mode == "bm25":
            assert self.bm25 is not None
            return self.bm25.search(question, k), Usage()
        assert self.embedder is not None and self.store is not None
        vector, usage = embed_query(self.embedder, question)
        if mode == "dense":
            return dense_search(self.store, self.index_version, vector, k), usage
        assert self.bm25 is not None
        passages = hybrid_search(
            question,
            vector,
            bm25=self.bm25,
            store=self.store,
            index_version=self.index_version,
            candidate_k=self.retrieval.candidate_k,
            rrf_k=self.retrieval.rrf_k,
            top_k=k,
        )
        return passages, usage

    def retrieve(
        self, question: str, timings: dict[str, float] | None = None
    ) -> tuple[list[RetrievedPassage], Usage]:
        """Run retrieval (and rerank) for a question.

        Args:
            question: Raw question text.
            timings: Optional dict that receives ``retrieval``/``rerank`` ms.

        Returns:
            Final passages ranked from 1 and the embedding usage.
        """
        if self.retrieval.mode == "none":
            return [], Usage()
        k = self.retrieval.candidate_k if self.reranker else self.retrieval.top_k
        with span("retrieval", mode=self.retrieval.mode, k=k) as step:
            passages, usage = self._first_stage(question, k)
            step.set("passages", len(passages))
        if timings is not None:
            timings["retrieval"] = step.elapsed_ms
        if self.reranker is not None:
            with span("rerank", model=self.reranker.model_id, top_k=self.retrieval.top_k) as step:
                passages = rerank(self.reranker, question, passages, self.retrieval.top_k)
            if timings is not None:
                timings["rerank"] = step.elapsed_ms
        return passages, usage

    def answer(self, question: str) -> PipelineResult:
        """Answer one question end to end.

        Args:
            question: Raw user question.

        Returns:
            Answer (disclaimer included), decision, passages, citations, summed
            usage, per-step and total timings, and the run identifiers.
        """
        timings: dict[str, float] = {}
        passages: list[RetrievedPassage] = []
        citations: tuple[int, ...] = ()
        usage = Usage()
        with span(
            "query",
            config_id=self.config_id,
            index_version=self.index_version,
            prompt_version=self.prompt_version,
        ) as total:
            with span("guardrail") as step:
                refusal = guardrail.check(question)
                step.set("decision", refusal.value if refusal else "pass")
            timings["guardrail"] = step.elapsed_ms
            if refusal is not None:
                decision = refusal
                answer = with_disclaimer(guardrail.refusal_message(refusal))
            else:
                passages, usage = self.retrieve(question, timings)
                with span(
                    "generation", provider=self.chat_model.provider, model=self.chat_model.model
                ) as step:
                    result = generate_answer(
                        self.chat_model,
                        self.template,
                        question,
                        passages,
                        max_output_tokens=self.max_output_tokens,
                    )
                    step.set("input_tokens", result.usage.input_tokens)
                    step.set("output_tokens", result.usage.output_tokens)
                    step.set("cached", result.cached)
                timings["generation"] = step.elapsed_ms
                decision = result.decision
                answer = result.answer
                citations = result.citations
                usage = usage + result.usage
            total.set("decision", decision.value)
        timings["total"] = total.elapsed_ms
        return PipelineResult(
            question=question,
            answer=answer,
            decision=decision,
            passages=tuple(passages),
            citations=citations,
            usage=usage,
            timings_ms=timings,
            config_id=self.config_id,
            index_version=self.index_version,
            prompt_version=self.prompt_version,
        )


def build_pipeline(
    config: ExperimentConfig,
    *,
    store: IndexStore | None,
    index_version: str | None,
    cache: ResponseCache | None,
) -> QueryPipeline:
    """Build the pipeline an experiment config describes.

    The BM25 index is built once here from ``store.load_chunks(index_version)``.

    Args:
        config: Experiment config.
        store: Index store; required unless ``retrieval.mode`` is ``none``.
        index_version: Index version; None means ``store.latest_version()``.
        cache: LLM response cache, or None to always call the providers.

    Raises:
        ValueError: Store or index missing, or a model is not configured.
    """
    retrieval = config.retrieval
    template = load_prompt(config.generation.prompt)
    chat_model = make_chat_model(config.generation.model, cache=cache)
    reranker = make_reranker(retrieval.rerank) if retrieval.rerank.enabled else None
    if retrieval.mode == "none":
        return QueryPipeline(
            config_id=config.config_id,
            retrieval=retrieval,
            chat_model=chat_model,
            template=template,
            max_output_tokens=config.generation.model.max_output_tokens,
        )
    if store is None:
        raise ValueError(f"retrieval.mode={retrieval.mode} needs an index store")
    version = index_version or store.latest_version()
    if not version:
        raise ValueError("no index version found; run `tipeval index build --config ...` first")
    bm25 = BM25Index(store.load_chunks(version)) if retrieval.mode in ("bm25", "hybrid") else None
    embedder = None
    if retrieval.mode in ("dense", "hybrid"):
        assert config.index.embedding is not None  # guaranteed by ExperimentConfig validation
        embedder = make_embedder(config.index.embedding, cache=cache)
    return QueryPipeline(
        config_id=config.config_id,
        retrieval=retrieval,
        chat_model=chat_model,
        template=template,
        max_output_tokens=config.generation.model.max_output_tokens,
        store=store,
        index_version=version,
        bm25=bm25,
        embedder=embedder,
        reranker=reranker,
    )


def open_store(config: ExperimentConfig) -> IndexStore | None:
    """Open the index store from ``DATABASE_URL`` when the config retrieves.

    Returns:
        An ``IndexStore``, or None for ``retrieval.mode: none``.

    Raises:
        ValueError: ``DATABASE_URL`` is not set.
    """
    if config.retrieval.mode == "none":
        return None
    dsn = os.environ.get(DATABASE_URL_ENV, "").strip()
    if not dsn:
        raise ValueError(f"environment variable {DATABASE_URL_ENV} is not set")
    from tipeval.index.store import IndexStore

    return IndexStore(dsn)
