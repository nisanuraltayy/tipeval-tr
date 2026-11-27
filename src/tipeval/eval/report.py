"""Metric registry and display rules shared by the diff report, the gate and the CLI.

PRD §4 rule: M6 is a prerequisite. When the judge disagrees with humans
(kappa < 0.60) the judge-based metrics M3 and M4 are *withheld*; when no human
labels exist yet they are shown but marked *unvalidated*.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from tipeval.eval.metrics import MetricValue

Unit = Literal["ratio", "seconds", "usd", "count"]
JudgeState = Literal["no_judge", "unvalidated", "trusted", "withheld"]


@dataclass(frozen=True, slots=True)
class MetricDef:
    """How one metric is named, compared and formatted."""

    name: str
    code: str
    label: str
    higher_is_better: bool
    unit: Unit
    judge_based: bool = False


METRICS: tuple[MetricDef, ...] = (
    MetricDef("recall_at_5", "M1", "Retrieval Recall@5", True, "ratio"),
    MetricDef("mrr", "M2", "Retrieval MRR", True, "ratio"),
    MetricDef("correctness", "M3", "Answer correctness", True, "ratio", judge_based=True),
    MetricDef(
        "unsupported_claim_rate", "M4", "Unsupported claim rate", False, "ratio", judge_based=True
    ),
    MetricDef("refusal_accuracy", "M5", "Refusal accuracy", True, "ratio"),
    MetricDef("over_refusal_rate", "M5'", "Over-refusal rate (answerable)", False, "ratio"),
    MetricDef("judge_kappa", "M6", "Judge-human Cohen kappa", True, "ratio"),
    MetricDef("latency_p50_s", "M7'", "Latency p50", False, "seconds"),
    MetricDef("latency_p95_s", "M7", "Latency p95", False, "seconds"),
    MetricDef("cost_per_question_usd", "M8", "Pipeline cost / question", False, "usd"),
    MetricDef("eval_wall_time_s_per_question", "M9", "Eval wall time / question", False, "seconds"),
    MetricDef("eval_cost_per_question_usd", "M9", "Eval cost / question", False, "usd"),
    MetricDef("question_errors", "-", "Questions that raised", False, "count"),
    MetricDef("judge_errors", "-", "Questions the judge failed on", False, "count"),
)
METRICS_BY_NAME: dict[str, MetricDef] = {m.name: m for m in METRICS}


def metric_value(run: Mapping[str, Any], name: str) -> MetricValue | None:
    """Return a metric of a loaded run, or None when it is unavailable.

    Per-question metrics come from ``run["metrics"]``; M6 from
    ``run["judge_validation"]``; M9 and the error counts from ``run["totals"]``.
    ``judge_errors`` is None when the run has no judge.
    """
    totals = run.get("totals", {})
    questions = int(totals.get("questions", 0))
    if name == "judge_kappa":
        validation = run.get("judge_validation") or {}
        kappa = validation.get("kappa")
        if kappa is None:
            return None
        return MetricValue(float(kappa), None, None, int(validation.get("n", 0)))
    if name == "eval_wall_time_s_per_question":
        if not questions:
            return None
        return MetricValue(float(totals["wall_time_s"]) / questions, None, None, questions)
    if name == "eval_cost_per_question_usd":
        if not questions:
            return None
        return MetricValue(float(totals["total_cost_usd"]) / questions, None, None, questions)
    if name == "question_errors":
        return MetricValue(float(totals.get("errors", 0)), None, None, questions)
    if name == "judge_errors":
        if not run.get("judge_enabled"):
            return None
        return MetricValue(float(judge_error_count(run)), None, None, questions)
    return metric_from_dict(run.get("metrics", {}).get(name))


def judge_failed(record: Mapping[str, Any]) -> bool:
    """True when a judge verdict of this question record has ``status == "judge_error"``."""
    judge = record.get("judge") or {}
    return any(
        (judge.get(kind) or {}).get("status") == "judge_error"
        for kind in ("correctness", "faithfulness")
    )


def judge_error_count(run: Mapping[str, Any]) -> int:
    """Questions whose judge call failed (``totals.judge_errors``, else counted from records)."""
    stored = run.get("totals", {}).get("judge_errors")
    if stored is not None:
        return int(stored)
    return sum(1 for record in run.get("questions", []) if judge_failed(record))


def metric_from_dict(raw: Mapping[str, Any] | None) -> MetricValue | None:
    """Rebuild a :class:`MetricValue` from its run.json form."""
    if raw is None:
        return None
    return MetricValue(
        value=float(raw["value"]),
        ci_low=None if raw.get("ci_low") is None else float(raw["ci_low"]),
        ci_high=None if raw.get("ci_high") is None else float(raw["ci_high"]),
        n=int(raw.get("n", 0)),
    )


def judge_state(run: Mapping[str, Any]) -> JudgeState:
    """Classify whether the judge-based metrics of a run may be presented."""
    if not run.get("judge_enabled"):
        return "no_judge"
    trusted = (run.get("judge_validation") or {}).get("judge_trusted")
    if trusted is None:
        return "unvalidated"
    return "trusted" if trusted else "withheld"


def withheld_note(run: Mapping[str, Any]) -> str:
    """Text shown in place of M3/M4 when the judge failed validation."""
    validation = run.get("judge_validation") or {}
    kappa = validation.get("kappa")
    threshold = validation.get("threshold", 0.60)
    kappa_text = "n/a" if kappa is None else f"{kappa:.2f}"
    return f"withheld (judge kappa {kappa_text} < {threshold:.2f})"


def format_number(value: float, unit: Unit) -> str:
    """Format one number in the metric's unit."""
    if unit == "seconds":
        return f"{value:.2f} s"
    if unit == "usd":
        return f"${value:.4f}"
    if unit == "count":
        return f"{value:.0f}"
    return f"{value:.3f}"


def format_metric(value: MetricValue | None, unit: Unit) -> str:
    """Format a value with its 95% CI, e.g. ``0.850 [0.790, 0.900]``."""
    if value is None:
        return "n/a"
    text = format_number(value.value, unit)
    if value.ci_low is not None and value.ci_high is not None:
        low = format_number(value.ci_low, unit)
        high = format_number(value.ci_high, unit)
        text += f" [{low}, {high}]"
    return text


def display_metric(run: Mapping[str, Any], metric: MetricDef) -> str:
    """Format a metric of a run, applying the M6 withholding rule to M3/M4."""
    value = metric_value(run, metric.name)
    if metric.judge_based:
        state = judge_state(run)
        if state == "withheld":
            return withheld_note(run)
        if state == "unvalidated" and value is not None:
            return f"{format_metric(value, metric.unit)} (unvalidated)"
    return format_metric(value, metric.unit)


def is_presentable(run: Mapping[str, Any], metric: MetricDef) -> bool:
    """False for M3/M4 when the judge failed validation (they must not be compared)."""
    return not (metric.judge_based and judge_state(run) == "withheld")
