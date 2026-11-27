"""CI regression gate (FR-18): compare a run's metrics with ``configs/gate.yaml``.

Each rule yields PASS, FAIL or SKIP. SKIP means the run cannot produce the
metric (no judge, ``retrieval.mode: none``, no human labels yet, judge failed
on every eligible question) or the PRD withholds it (M3/M4 while judge
kappa < 0.60). Any FAIL fails the gate; judge failures fail the
``judge_errors`` rule, so a broken judge never passes silently.
"""

from __future__ import annotations

import operator
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from tipeval.eval.report import (
    METRICS_BY_NAME,
    format_number,
    judge_error_count,
    judge_state,
    metric_value,
    withheld_note,
)

Status = Literal["PASS", "FAIL", "SKIP"]
DEFAULT_GATE_PATH = Path("configs/gate.yaml")

_OPS: dict[str, Callable[[float, float], bool]] = {
    ">=": operator.ge,
    "<=": operator.le,
    ">": operator.gt,
    "<": operator.lt,
}


class GateRule(BaseModel):
    """One threshold: ``<metric> <op> <value>``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: str
    op: Literal[">=", "<=", ">", "<"]
    value: float

    @field_validator("metric")
    @classmethod
    def _known_metric(cls, name: str) -> str:
        if name not in METRICS_BY_NAME:
            raise ValueError(f"unknown gate metric {name!r}; known: {sorted(METRICS_BY_NAME)}")
        return name


class GateConfig(BaseModel):
    """The gate file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int = 1
    rules: tuple[GateRule, ...]


@dataclass(frozen=True, slots=True)
class GateRow:
    """Outcome of one rule."""

    metric: str
    code: str
    rule: str
    actual: str
    status: Status
    note: str = ""


def load_gate(path: Path = DEFAULT_GATE_PATH) -> GateConfig:
    """Load and validate a gate file."""
    return GateConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def evaluate_gate(run: Mapping[str, Any], gate: GateConfig) -> list[GateRow]:
    """Evaluate every rule of the gate against a loaded run.

    Point estimates are compared with the thresholds; CIs are reported by the
    diff, not used by the gate.
    """
    rows: list[GateRow] = []
    state = judge_state(run)
    for rule in gate.rules:
        definition = METRICS_BY_NAME[rule.metric]
        rule_text = f"{rule.op} {format_number(rule.value, definition.unit)}"
        if definition.judge_based and state == "withheld":
            rows.append(
                GateRow(rule.metric, definition.code, rule_text, "-", "SKIP", withheld_note(run))
            )
            continue
        value = metric_value(run, rule.metric)
        if value is None:
            rows.append(
                GateRow(
                    rule.metric,
                    definition.code,
                    rule_text,
                    "n/a",
                    "SKIP",
                    _skip_reason(run, rule.metric),
                )
            )
            continue
        passed = _OPS[rule.op](value.value, rule.value)
        note = "unvalidated judge" if definition.judge_based and state == "unvalidated" else ""
        rows.append(
            GateRow(
                rule.metric,
                definition.code,
                rule_text,
                format_number(value.value, definition.unit),
                "PASS" if passed else "FAIL",
                note,
            )
        )
    return rows


def _skip_reason(run: Mapping[str, Any], metric: str) -> str:
    if metric in ("recall_at_5", "mrr") and not run.get("eval", {}).get("retrieval_enabled", True):
        return "retrieval mode none"
    judge_metric = metric in ("correctness", "unsupported_claim_rate", "judge_errors")
    if judge_metric and not run.get("judge_enabled"):
        return "no judge configured"
    if metric == "judge_kappa":
        return "no judge" if not run.get("judge_enabled") else "no human labels yet"
    judge_errors = judge_error_count(run)
    if metric in ("correctness", "unsupported_claim_rate") and judge_errors:
        return f"judge failed on {judge_errors} questions"
    return "no eligible questions"


def gate_passed(rows: Sequence[GateRow]) -> bool:
    """True when no rule failed."""
    return all(row.status != "FAIL" for row in rows)


def format_gate_table(rows: Sequence[GateRow]) -> str:
    """Plain-text table for CI logs."""
    header = ("code", "metric", "rule", "actual", "status", "note")
    table = [header] + [(r.code, r.metric, r.rule, r.actual, r.status, r.note) for r in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]
    lines = [
        "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip() for row in table
    ]
    lines.insert(1, "  ".join("-" * w for w in widths))
    verdict = "GATE PASSED" if gate_passed(rows) else "GATE FAILED"
    return "\n".join([*lines, "", verdict])


def run_gate(run: Mapping[str, Any], gate_path: Path = DEFAULT_GATE_PATH) -> int:
    """Print the gate table and return the process exit code (1 on any FAIL)."""
    rows = evaluate_gate(run, load_gate(gate_path))
    print(format_gate_table(rows))
    return 0 if gate_passed(rows) else 1
