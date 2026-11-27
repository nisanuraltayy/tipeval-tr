"""FastAPI demo server (PRD §6, §9).

Demo questions are not stored: the server keeps no LLM response cache, writes
no request log of its own and puts no question text into telemetry.
"""

from __future__ import annotations

from importlib import resources
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from tipeval.config import load_config
from tipeval.pipeline import QueryPipeline, build_pipeline, open_store
from tipeval.types import PipelineResult


class AskRequest(BaseModel):
    """Body of ``POST /ask``."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=2000)


class CitationOut(BaseModel):
    """One cited passage."""

    number: int
    chunk_id: str
    source_id: str
    heading_path: list[str]
    text: str


class UsageOut(BaseModel):
    """Token usage and cost of the request."""

    input_tokens: int
    output_tokens: int
    cost_usd: float


class AskResponse(BaseModel):
    """Body returned by ``POST /ask``."""

    answer: str
    decision: str
    citations: list[CitationOut]
    timings_ms: dict[str, float]
    usage: UsageOut
    config_id: str
    index_version: str
    prompt_version: str


class HealthResponse(BaseModel):
    """Body returned by ``GET /health``."""

    status: str
    config_id: str
    retrieval_mode: str
    index_version: str
    prompt_version: str


def to_response(result: PipelineResult) -> AskResponse:
    """Convert a pipeline result to the API schema (cited passages only)."""
    citations = []
    for number in result.citations:
        chunk = result.passages[number - 1].chunk
        citations.append(
            CitationOut(
                number=number,
                chunk_id=chunk.chunk_id,
                source_id=chunk.source_id,
                heading_path=list(chunk.heading_path),
                text=chunk.text,
            )
        )
    return AskResponse(
        answer=result.answer,
        decision=result.decision.value,
        citations=citations,
        timings_ms=result.timings_ms,
        usage=UsageOut(
            input_tokens=result.usage.input_tokens,
            output_tokens=result.usage.output_tokens,
            cost_usd=result.usage.cost_usd,
        ),
        config_id=result.config_id,
        index_version=result.index_version,
        prompt_version=result.prompt_version,
    )


def _index_html() -> str:
    return resources.files("tipeval").joinpath("static/index.html").read_text(encoding="utf-8")


def create_app(
    config_path: str | Path | None = None, *, pipeline: QueryPipeline | None = None
) -> FastAPI:
    """Create the demo app for one experiment config.

    Args:
        config_path: Experiment config YAML; ignored when ``pipeline`` is given.
        pipeline: Ready pipeline (tests); built from the config when None, with
            the index store from ``DATABASE_URL`` and no response cache.

    Returns:
        The FastAPI application.

    Raises:
        ValueError: Neither a config path nor a pipeline is given.
    """
    if pipeline is None:
        if config_path is None:
            raise ValueError("create_app needs a config path or a ready pipeline")
        config = load_config(config_path)
        pipeline = build_pipeline(config, store=open_store(config), index_version=None, cache=None)
    query_pipeline = pipeline
    page = _index_html()

    app = FastAPI(
        title="TıpEval-TR demo",
        description=(
            "Bası yarası bakımı için kaynak gösteren Türkçe RAG demosu. Tıbbi cihaz değildir."
        ),
        version="0.1.0",
    )

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse(page)

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            config_id=query_pipeline.config_id,
            retrieval_mode=query_pipeline.retrieval.mode,
            index_version=query_pipeline.index_version,
            prompt_version=query_pipeline.prompt_version,
        )

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        return to_response(query_pipeline.answer(request.question))

    return app
