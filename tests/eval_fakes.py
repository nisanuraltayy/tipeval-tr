"""Deterministic fakes shared by the eval-lane tests (no network, no database)."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from typing import Any

from tipeval.config import ExperimentConfig
from tipeval.eval.dataset import GoldItem
from tipeval.types import Chunk, Completion, Decision, PipelineResult, RetrievedPassage, Usage


class FakeChat:
    """A ChatModel whose reply is computed from the prompt by ``reply``."""

    def __init__(
        self,
        reply: Callable[[str, str], str],
        *,
        cost_usd: float = 0.001,
    ) -> None:
        self.provider = "fake"
        self.model = "fake-judge"
        self.reply = reply
        self.cost_usd = cost_usd
        self.calls: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def complete(self, system: str, user: str, *, max_output_tokens: int) -> Completion:
        with self._lock:
            self.calls.append((system, user))
        return Completion(
            text=self.reply(system, user),
            provider=self.provider,
            model=self.model,
            usage=Usage(10, 5, self.cost_usd),
        )


def is_correctness_prompt(system: str) -> bool:
    """True for the correctness judge prompt, False for the faithfulness prompt."""
    return "grader" in system


def canned_judge(
    label: str = "correct", claims: Sequence[tuple[str, bool]] = (("iddia", True),)
) -> FakeChat:
    """A judge that always returns the same label and claim verdicts."""

    def reply(system: str, user: str) -> str:
        if is_correctness_prompt(system):
            return json.dumps({"label": label, "rationale": "ok"})
        return json.dumps(
            {
                "claims": [
                    {"claim": c, "supported": s, "passages": [1] if s else []} for c, s in claims
                ]
            }
        )

    return FakeChat(reply)


def item(
    qid: str,
    category: str = "factual",
    chunks: Sequence[str] = ("src#0001",),
    *,
    question: str | None = None,
) -> GoldItem:
    """Build a gold item."""
    return GoldItem(
        id=qid,
        question=question or f"Soru {qid}?",
        gold_answer=f"Altın cevap {qid}.",
        supporting_chunk_ids=tuple(chunks) if category != "out_of_scope" else (),
        category=category,  # type: ignore[arg-type]
        difficulty="easy",
        source_ids=("src",),
    )


def result(
    question: str,
    *,
    decision: Decision = Decision.ANSWERED,
    chunk_ids: Sequence[str] = (),
    citations: Sequence[int] = (1,),
    cost_usd: float = 0.002,
    answer: str = "Cevap [1].",
) -> PipelineResult:
    """Build a pipeline result with passages ranked in the given order."""
    passages = tuple(
        RetrievedPassage(
            chunk=Chunk(chunk_id=cid, source_id=cid.split("#")[0], ordinal=i, text=f"Pasaj {cid}"),
            score=1.0 / (i + 1),
            rank=i + 1,
            retriever="hybrid",
        )
        for i, cid in enumerate(chunk_ids)
    )
    return PipelineResult(
        question=question,
        answer=answer,
        decision=decision,
        passages=passages,
        citations=tuple(citations),
        usage=Usage(100, 20, cost_usd),
        timings_ms={"retrieval": 1.0, "generation": 2.0},
        index_version="idx-1",
        prompt_version="answer.v1",
    )


def config(mode: str = "hybrid", *, judge: bool = True, samples: int = 200) -> ExperimentConfig:
    """A valid experiment config with fake models."""
    raw: dict[str, Any] = {
        "experiment_id": "T",
        "name": "test",
        "index": {"embedding": {"kind": "fake", "model": "fake-emb"}},
        "retrieval": {"mode": mode},
        "generation": {"model": {"kind": "fake", "vendor": "gen", "model": "fake-gen"}},
        "eval": {"seed": 7, "bootstrap_samples": samples, "concurrency": 4},
    }
    if judge:
        raw["judge"] = {"model": {"kind": "fake", "vendor": "judge", "model": "fake-judge"}}
    return ExperimentConfig.model_validate(raw)


def metric(value: float, low: float | None = None, high: float | None = None, n: int = 10) -> dict:
    """run.json form of one metric."""
    return {"value": value, "ci_low": low, "ci_high": high, "n": n}


def synthetic_run(**overrides: Any) -> dict[str, Any]:
    """A minimal, internally consistent run.json dict for gate/diff/errors tests."""
    run: dict[str, Any] = {
        "schema_version": 1,
        "run_id": "20260101T000000Z-T-abc",
        "config_id": "T-abc",
        "index_version": "idx-1",
        "prompt_versions": {"generation": "answer.v1"},
        "dataset": {"split": "dev", "sha256": "f" * 64, "n_items": 10},
        "git_commit": None,
        "eval": {"retrieval_enabled": True, "recall_k": 5},
        "judge_enabled": True,
        "judge_validation": {"kappa": 0.8, "n": 100, "judge_trusted": True, "threshold": 0.6},
        "totals": {
            "questions": 300,
            "errors": 0,
            "judge_errors": 0,
            "wall_time_s": 600.0,
            "pipeline_cost_usd": 1.5,
            "judge_cost_usd": 1.5,
            "total_cost_usd": 3.0,
        },
        "metrics": {
            "recall_at_5": metric(0.9, 0.85, 0.95),
            "mrr": metric(0.75, 0.7, 0.8),
            "correctness": metric(0.85, 0.8, 0.9),
            "unsupported_claim_rate": metric(0.03, 0.01, 0.05),
            "refusal_accuracy": metric(0.97, 0.9, 1.0),
            "over_refusal_rate": metric(0.02, 0.0, 0.05),
            "latency_p50_s": metric(1.5, 1.2, 1.8),
            "latency_p95_s": metric(3.0, 2.5, 3.5),
            "cost_per_question_usd": metric(0.005, 0.004, 0.006),
        },
        "by_category": {},
        "questions": [],
    }
    run.update(overrides)
    return run


def record(qid: str, category: str = "factual", **overrides: Any) -> dict[str, Any]:
    """A run.json question record of a correctly handled question (override fields to break it)."""
    refusal = category == "out_of_scope"
    retrieved = [{"chunk_id": f"{qid}#0001", "rank": 1, "score": 1.0, "retriever": "hybrid"}]
    judge = {
        "correctness": {"status": "judged", "label": "correct", "score": 1.0},
        "correctness_skipped": None,
        "faithfulness": None,
        "usage": {"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
    }
    rec: dict[str, Any] = {
        "id": qid,
        "category": category,
        "difficulty": "easy",
        "question": f"Soru {qid}?",
        "expected_refusal": refusal,
        "gold_chunk_ids": [] if refusal else [f"{qid}#0001"],
        "error": None,
        "decision": "refused_emergency" if refusal else "answered",
        "is_refusal": refusal,
        "answer": "Yönlendirme." if refusal else "Cevap [1].",
        "citations": [] if refusal else [1],
        "retrieved": [] if refusal else retrieved,
        "gold_ranks": [] if refusal else [1],
        "hit_at_5": None if refusal else 1.0,
        "reciprocal_rank": None if refusal else 1.0,
        "gold_in_context": None if refusal else True,
        "latency_s": 0.5,
        "timings_ms": {},
        "usage": {"input_tokens": 100, "output_tokens": 20, "cost_usd": 0.002},
        "index_version": "idx-1",
        "prompt_version": "answer.v1",
        "judge": None if refusal else judge,
        "correctness_score": None if refusal else 1.0,
        "total_claims": None if refusal else 2,
        "unsupported_claims": None if refusal else 0,
    }
    rec.update(overrides)
    return rec


def with_label(rec: dict[str, Any], label: str) -> dict[str, Any]:
    """Return a copy of ``rec`` whose judge correctness label (and score) is ``label``."""
    scores = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
    judge = dict(rec["judge"] or {})
    judge["correctness"] = {"status": "judged", "label": label, "score": scores[label]}
    return {**rec, "judge": judge, "correctness_score": scores[label]}
