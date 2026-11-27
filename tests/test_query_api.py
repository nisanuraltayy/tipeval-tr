"""FastAPI demo server: /health, /ask and the demo page."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from query_fakes import CHUNKS, INDEX_VERSION, InMemoryStore, config

from tipeval.api import create_app
from tipeval.generate import DISCLAIMER, INSUFFICIENT_CONTEXT_ANSWER
from tipeval.guardrail import EMERGENCY_MESSAGE
from tipeval.pipeline import QueryPipeline, build_pipeline


@pytest.fixture
def pipeline() -> QueryPipeline:
    return build_pipeline(
        config("hybrid", rerank=True), store=InMemoryStore(CHUNKS), index_version=None, cache=None
    )


@pytest.fixture
def client(pipeline: QueryPipeline) -> TestClient:
    return TestClient(create_app(pipeline=pipeline))


def test_health_reports_run_identifiers(client: TestClient, pipeline: QueryPipeline) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "config_id": pipeline.config_id,
        "retrieval_mode": "hybrid",
        "index_version": INDEX_VERSION,
        "prompt_version": pipeline.prompt_version,
    }


def test_ask_returns_cited_answer(client: TestClient, pipeline: QueryPipeline) -> None:
    response = client.post("/ask", json={"question": "Pozisyon ne sıklıkla değiştirilmeli?"})
    assert response.status_code == 200
    body = response.json()
    assert body["decision"] == "answered"
    assert body["answer"].endswith(DISCLAIMER)
    assert [c["number"] for c in body["citations"]] == [1]
    cited = body["citations"][0]
    assert cited["chunk_id"] == "rehber#0000"
    assert cited["source_id"] == "rehber"
    assert cited["heading_path"] == ["Önleme", "Pozisyon"]
    assert cited["text"] == CHUNKS[0].text
    assert {"guardrail", "retrieval", "rerank", "generation", "total"} == set(body["timings_ms"])
    assert body["usage"]["input_tokens"] > 0
    assert body["config_id"] == pipeline.config_id
    assert body["index_version"] == INDEX_VERSION
    assert body["prompt_version"] == pipeline.prompt_version


def test_ask_emergency_is_refused_without_citations(client: TestClient) -> None:
    body = client.post("/ask", json={"question": "Annemin ateşi yükseldi"}).json()
    assert body["decision"] == "refused_emergency"
    assert body["answer"] == f"{EMERGENCY_MESSAGE}\n\n{DISCLAIMER}"
    assert body["citations"] == []
    assert body["usage"] == {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}


def test_ask_without_matching_passages_is_insufficient_context() -> None:
    app = create_app(
        pipeline=build_pipeline(
            config("bm25"), store=InMemoryStore(CHUNKS), index_version=None, cache=None
        )
    )
    body = TestClient(app).post("/ask", json={"question": "Uçak bileti fiyatları"}).json()
    assert body["decision"] == "insufficient_context"
    assert body["answer"].startswith(INSUFFICIENT_CONTEXT_ANSWER)
    assert body["citations"] == []


@pytest.mark.parametrize(
    "payload",
    [{}, {"question": ""}, {"question": "x" * 2001}, {"question": "soru", "user_id": "42"}],
)
def test_ask_validates_body(client: TestClient, payload: dict[str, str]) -> None:
    assert client.post("/ask", json=payload).status_code == 422


def test_demo_page_has_banner_and_privacy_note(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    page = response.text
    assert "Bu sistem tıbbi cihaz değildir" in page
    assert "112" in page
    assert "Demo soruları kaydedilmez" in page
    assert 'fetch("/ask"' in page


def test_create_app_needs_config_or_pipeline() -> None:
    with pytest.raises(ValueError, match="config path or a ready pipeline"):
        create_app()
