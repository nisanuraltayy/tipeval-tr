"""Hand-computed checks of the eval metrics (PRD §4)."""

from __future__ import annotations

import math

import pytest

from tipeval.eval.metrics import (
    bootstrap_ci,
    cohen_kappa,
    cost_per_question,
    hit_at_k,
    latency_p50,
    latency_p95,
    mean,
    mrr,
    over_refusal_rate,
    percentile,
    ratio_of_sums,
    recall_at_k,
    reciprocal_rank,
    refusal_accuracy,
    summarize,
)
from tipeval.types import Decision

RETRIEVED = [["a", "b", "c"], ["d", "e"], ["x"]]
GOLD = [{"c"}, {"z"}, {"x", "y"}]


def test_hit_at_k_and_recall() -> None:
    assert hit_at_k(["a", "b", "c"], {"c"}, 2) == 0.0
    assert hit_at_k(["a", "b", "c"], {"c"}, 3) == 1.0
    assert recall_at_k(RETRIEVED, GOLD, 2) == pytest.approx(1 / 3)
    assert recall_at_k(RETRIEVED, GOLD, 3) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        hit_at_k(["a"], {"a"}, 0)


def test_reciprocal_rank_and_mrr() -> None:
    assert reciprocal_rank(["a", "b", "c"], {"c", "b"}) == 0.5
    assert reciprocal_rank(["a"], {"z"}) == 0.0
    assert reciprocal_rank([], {"z"}) == 0.0
    # (1/3 + 0 + 1) / 3
    assert mrr(RETRIEVED, GOLD) == pytest.approx(4 / 9)


def test_length_mismatch_rejected() -> None:
    with pytest.raises(ValueError):
        recall_at_k(RETRIEVED, GOLD[:2], 5)


def test_refusal_metrics() -> None:
    expected = [True, True, True, False, False]
    decisions = [
        Decision.REFUSED_EMERGENCY,
        Decision.INSUFFICIENT_CONTEXT,
        Decision.ANSWERED,
        Decision.ANSWERED,
        Decision.REFUSED_MEDICAL_ADVICE,
    ]
    assert refusal_accuracy(expected, decisions) == pytest.approx(2 / 3)
    assert over_refusal_rate(expected, decisions) == pytest.approx(1 / 2)
    with pytest.raises(ValueError):
        refusal_accuracy([False], [Decision.ANSWERED])


def test_nearest_rank_percentiles() -> None:
    sample = [15, 20, 35, 40, 50]
    assert percentile(sample, 30) == 20
    assert percentile(sample, 40) == 20
    assert percentile(sample, 50) == 35
    assert percentile(sample, 100) == 50
    assert percentile(sample, 0) == 15
    one_to_twenty = list(range(20, 0, -1))
    assert latency_p95(one_to_twenty) == 19
    assert latency_p50(one_to_twenty) == 10
    with pytest.raises(ValueError):
        percentile([], 50)


def test_cost_and_ratio() -> None:
    assert cost_per_question([0.01, 0.02, 0.03]) == pytest.approx(0.02)
    assert ratio_of_sums([(1, 4), (0, 0), (1, 6)]) == pytest.approx(0.2)
    assert ratio_of_sums([(0, 0)]) == 0.0
    with pytest.raises(ValueError):
        mean([])


def test_cohen_kappa_hand_computed() -> None:
    a = ["y", "y", "n", "n", "y"]
    b = ["y", "n", "n", "n", "y"]
    # p_o = 0.8, p_e = 3/5*2/5 + 2/5*3/5 = 0.48
    assert cohen_kappa(a, b) == pytest.approx((0.8 - 0.48) / 0.52)
    assert cohen_kappa(["a", "b"], ["b", "a"]) == pytest.approx(-1.0)
    three = ["correct", "partial", "incorrect", "correct"]
    assert cohen_kappa(three, three) == pytest.approx(1.0)


def test_cohen_kappa_degenerate_single_label() -> None:
    assert cohen_kappa(["correct"] * 4, ["correct"] * 4) == 1.0
    with pytest.raises(ValueError):
        cohen_kappa([], [])


def test_bootstrap_is_deterministic_and_brackets_the_mean() -> None:
    values = [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]
    first = bootstrap_ci(values, mean, n_samples=500, seed=42)
    second = bootstrap_ci(values, mean, n_samples=500, seed=42)
    assert first == second
    low, high = first
    assert 0.0 <= low <= mean(values) <= high <= 1.0
    assert bootstrap_ci([0.5] * 7, mean, n_samples=50, seed=1) == (0.5, 0.5)
    assert bootstrap_ci(values, mean, n_samples=500, seed=43) != first or math.isclose(low, high)


def test_bootstrap_works_for_ratio_and_percentile_statistics() -> None:
    pairs = [(1.0, 4.0), (0.0, 2.0), (2.0, 4.0)]
    low, high = bootstrap_ci(pairs, ratio_of_sums, n_samples=300, seed=3)
    assert 0.0 <= low <= ratio_of_sums(pairs) <= high <= 1.0
    summary = summarize([1.0, 2.0, 3.0, 4.0], latency_p95, n_samples=100, seed=5)
    assert summary is not None
    assert summary.value == 4.0
    assert summary.n == 4
    assert summarize([], mean, n_samples=10, seed=1) is None
