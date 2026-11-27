"""Aggregate per-question records of a run into metrics with bootstrap CIs (FR-15).

Works on the JSON records stored in run.json, so the same code scores a fresh
run and recomputes breakdowns for an old one.

Inclusion rules:
- Questions whose pipeline call raised (``error`` set) are excluded everywhere
  and counted in ``totals.errors``.
- Retrieval metrics (M1, M2) use answerable questions only and only when the
  experiment retrieves (``retrieval.mode != none``).
- M3 averages answerable questions: judged answers score 1 / 0.5 / 0, refused
  answerable questions score 0 when a judge ran; judge errors are excluded.
- M4 is micro-averaged: total unsupported claims / total claims.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from tipeval.eval.dataset import CATEGORIES
from tipeval.eval.metrics import (
    MetricValue,
    mean,
    percentile,
    ratio_of_sums,
    summarize,
)

Record = Mapping[str, Any]


def _p50(values: Sequence[float]) -> float:
    return percentile(values, 50)


def _p95(values: Sequence[float]) -> float:
    return percentile(values, 95)


def compute_metrics(
    records: Sequence[Record], *, retrieval_enabled: bool, n_samples: int, seed: int
) -> dict[str, dict[str, Any] | None]:
    """Compute every per-question metric with its 95% bootstrap CI.

    Args:
        records: Per-question records (run.json ``questions``).
        retrieval_enabled: False for configuration A (``retrieval.mode: none``).
        n_samples: Bootstrap resamples.
        seed: Bootstrap seed.

    Returns:
        Metric name to ``{"value", "ci_low", "ci_high", "n"}``, or None when the
        metric has no eligible question.
    """
    ok = [r for r in records if not r.get("error")]
    answerable = [r for r in ok if not r["expected_refusal"]]
    refusal_expected = [r for r in ok if r["expected_refusal"]]

    def stat(samples: Sequence[Any], fn: Any = mean) -> dict[str, Any] | None:
        value: MetricValue | None = summarize(samples, fn, n_samples=n_samples, seed=seed)
        return value.to_dict() if value else None

    hits: list[float] = []
    reciprocal: list[float] = []
    if retrieval_enabled:
        hits = [float(r["hit_at_5"]) for r in answerable if r.get("hit_at_5") is not None]
        reciprocal = [
            float(r["reciprocal_rank"]) for r in answerable if r.get("reciprocal_rank") is not None
        ]
    correctness = [
        float(r["correctness_score"]) for r in answerable if r.get("correctness_score") is not None
    ]
    claim_pairs = [
        (float(r["unsupported_claims"]), float(r["total_claims"]))
        for r in ok
        if r.get("total_claims") is not None
    ]
    latencies = [float(r["latency_s"]) for r in ok]
    costs = [float(r["usage"]["cost_usd"]) for r in ok]
    return {
        "recall_at_5": stat(hits),
        "mrr": stat(reciprocal),
        "correctness": stat(correctness),
        "unsupported_claim_rate": stat(claim_pairs, ratio_of_sums),
        "refusal_accuracy": stat([1.0 if r["is_refusal"] else 0.0 for r in refusal_expected]),
        "over_refusal_rate": stat([1.0 if r["is_refusal"] else 0.0 for r in answerable]),
        "latency_p50_s": stat(latencies, _p50),
        "latency_p95_s": stat(latencies, _p95),
        "cost_per_question_usd": stat(costs),
    }


def compute_by_category(
    records: Sequence[Record], *, retrieval_enabled: bool, n_samples: int, seed: int
) -> dict[str, dict[str, dict[str, Any] | None]]:
    """Per-category metrics (PRD §8: which configuration fails on which question type)."""
    breakdown: dict[str, dict[str, dict[str, Any] | None]] = {}
    for category in CATEGORIES:
        subset = [r for r in records if r["category"] == category]
        if subset:
            breakdown[category] = compute_metrics(
                subset, retrieval_enabled=retrieval_enabled, n_samples=n_samples, seed=seed
            )
    return breakdown
