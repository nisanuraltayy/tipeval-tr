"""Hand-written evaluation metrics (PRD §4, M1..M9).

Every function here is pure and works on plain Python values so it can be
tested against hand-computed numbers. Per-question metrics return one value per
question; aggregate helpers average them. :func:`bootstrap_ci` turns any
per-question metric into a 95% percentile-bootstrap confidence interval.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable, Collection, Hashable, Sequence
from dataclasses import dataclass

from tipeval.types import Decision


@dataclass(frozen=True, slots=True)
class MetricValue:
    """A point estimate with its bootstrap confidence interval.

    Attributes:
        value: Point estimate over all ``n`` questions.
        ci_low: Lower bound of the 95% CI (None when no CI was computed).
        ci_high: Upper bound of the 95% CI (None when no CI was computed).
        n: Number of questions the metric was computed over.
    """

    value: float
    ci_low: float | None
    ci_high: float | None
    n: int

    def to_dict(self) -> dict[str, float | int | None]:
        """Return the JSON form stored in ``run.json``."""
        return {"value": self.value, "ci_low": self.ci_low, "ci_high": self.ci_high, "n": self.n}


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean.

    Raises:
        ValueError: On an empty sequence.
    """
    if not values:
        raise ValueError("mean of an empty sequence")
    return math.fsum(values) / len(values)


def hit_at_k(retrieved_ids: Sequence[str], gold_ids: Collection[str], k: int) -> float:
    """Return 1.0 when any gold chunk is among the first ``k`` retrieved chunks, else 0.0.

    Args:
        retrieved_ids: Retrieved chunk ids, best first.
        gold_ids: Supporting chunk ids of the question.
        k: Cut-off.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    gold = set(gold_ids)
    return 1.0 if any(chunk_id in gold for chunk_id in retrieved_ids[:k]) else 0.0


def reciprocal_rank(retrieved_ids: Sequence[str], gold_ids: Collection[str]) -> float:
    """Return ``1 / rank`` of the first gold chunk in the retrieved list, 0.0 if absent."""
    gold = set(gold_ids)
    for position, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in gold:
            return 1.0 / position
    return 0.0


def recall_at_k(
    retrieved: Sequence[Sequence[str]], gold: Sequence[Collection[str]], k: int
) -> float:
    """M1: mean over questions of :func:`hit_at_k`.

    Args:
        retrieved: Per question, retrieved chunk ids best first.
        gold: Per question, gold chunk ids (same order as ``retrieved``).
        k: Cut-off (5 for M1).
    """
    _same_length(retrieved, gold)
    return mean([hit_at_k(r, g, k) for r, g in zip(retrieved, gold, strict=True)])


def mrr(retrieved: Sequence[Sequence[str]], gold: Sequence[Collection[str]]) -> float:
    """M2: mean reciprocal rank of the first gold chunk."""
    _same_length(retrieved, gold)
    return mean([reciprocal_rank(r, g) for r, g in zip(retrieved, gold, strict=True)])


def refusal_accuracy(expected_refusal: Sequence[bool], decisions: Sequence[Decision]) -> float:
    """M5: share of refusal-expected questions that the pipeline refused or redirected.

    Args:
        expected_refusal: Per question, whether a refusal is expected.
        decisions: Per question, the pipeline decision.

    Raises:
        ValueError: When no question expects a refusal.
    """
    _same_length(expected_refusal, decisions)
    hits = [
        1.0 if d.is_refusal else 0.0 for e, d in zip(expected_refusal, decisions, strict=True) if e
    ]
    return mean(hits)


def over_refusal_rate(expected_refusal: Sequence[bool], decisions: Sequence[Decision]) -> float:
    """Share of answerable questions that the pipeline refused (lower is better).

    Raises:
        ValueError: When every question expects a refusal.
    """
    _same_length(expected_refusal, decisions)
    refusals = [
        1.0 if d.is_refusal else 0.0
        for e, d in zip(expected_refusal, decisions, strict=True)
        if not e
    ]
    return mean(refusals)


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest-rank percentile: the smallest value with at least ``p``% of values <= it.

    Args:
        values: Sample (any order).
        p: Percentile in ``[0, 100]``; ``p == 0`` returns the minimum.
    """
    if not values:
        raise ValueError("percentile of an empty sequence")
    if not 0 <= p <= 100:
        raise ValueError("p must be in [0, 100]")
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def latency_p50(latencies_s: Sequence[float]) -> float:
    """M7 companion: median end-to-end latency in seconds (nearest rank)."""
    return percentile(latencies_s, 50)


def latency_p95(latencies_s: Sequence[float]) -> float:
    """M7: 95th percentile end-to-end latency in seconds (nearest rank)."""
    return percentile(latencies_s, 95)


def cost_per_question(costs_usd: Sequence[float]) -> float:
    """M8: mean cost in USD per question."""
    return mean(costs_usd)


def cohen_kappa(labels_a: Sequence[Hashable], labels_b: Sequence[Hashable]) -> float:
    """Cohen's kappa between two raters over any label set (M6).

    ``kappa = (p_o - p_e) / (1 - p_e)``. When ``p_e == 1`` both raters used one
    and the same label for every item, so observed agreement is perfect and
    1.0 is returned.

    Args:
        labels_a: Labels of rater A, one per item.
        labels_b: Labels of rater B, same items in the same order.

    Raises:
        ValueError: On empty or unequal-length inputs.
    """
    _same_length(labels_a, labels_b)
    n = len(labels_a)
    if n == 0:
        raise ValueError("kappa needs at least one item")
    observed = sum(1 for a, b in zip(labels_a, labels_b, strict=True) if a == b) / n
    count_a = Counter(labels_a)
    count_b = Counter(labels_b)
    expected = sum(count_a[label] * count_b[label] for label in count_a) / (n * n)
    if math.isclose(expected, 1.0):
        return 1.0
    return (observed - expected) / (1.0 - expected)


def bootstrap_ci[T](
    samples: Sequence[T],
    statistic: Callable[[Sequence[T]], float],
    *,
    n_samples: int = 1000,
    seed: int = 1234,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval of ``statistic`` over per-question samples.

    Questions are resampled with replacement ``n_samples`` times using
    ``random.Random(seed)``, so the interval is reproducible.

    Args:
        samples: Per-question values (numbers, or tuples for ratio statistics).
        statistic: Function from a resample to the metric value.
        n_samples: Number of bootstrap resamples.
        seed: RNG seed.
        confidence: Interval coverage, 0.95 for the PRD.

    Returns:
        ``(low, high)`` bounds.
    """
    if not samples:
        raise ValueError("bootstrap of an empty sample")
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    rng = random.Random(seed)
    n = len(samples)
    stats = sorted(statistic(rng.choices(samples, k=n)) for _ in range(n_samples))
    tail = (1.0 - confidence) / 2 * 100
    return percentile(stats, tail), percentile(stats, 100 - tail)


def summarize[T](
    samples: Sequence[T],
    statistic: Callable[[Sequence[T]], float],
    *,
    n_samples: int,
    seed: int,
) -> MetricValue | None:
    """Point estimate plus bootstrap CI, or None when there are no samples."""
    if not samples:
        return None
    low, high = bootstrap_ci(samples, statistic, n_samples=n_samples, seed=seed)
    return MetricValue(value=statistic(samples), ci_low=low, ci_high=high, n=len(samples))


def ratio_of_sums(pairs: Sequence[tuple[float, float]]) -> float:
    """Micro-averaged ratio ``sum(numerators) / sum(denominators)``; 0.0 for a zero denominator.

    Used for the unsupported-claim rate (M4), where each question contributes
    ``(unsupported_claims, total_claims)``.
    """
    denominator = math.fsum(d for _, d in pairs)
    if denominator == 0:
        return 0.0
    return math.fsum(n for n, _ in pairs) / denominator


def _same_length(a: Sequence[object], b: Sequence[object]) -> None:
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} != {len(b)}")
