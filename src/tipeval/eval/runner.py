"""Eval runner (FR-14, FR-15, FR-17).

Feeds every gold question to the query pipeline as if a user had asked it,
scores the result, judges it, aggregates metrics with bootstrap CIs and stores
one self-describing, versioned ``run.json`` per run.

The pipeline is passed in as a plain ``answer_fn``, so the runner does not
import the data or query lanes and the same code path serves the demo and the
measurement (PRD §6).
"""

from __future__ import annotations

import json
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tipeval.config import ExperimentConfig
from tipeval.eval.aggregate import compute_by_category, compute_metrics
from tipeval.eval.dataset import GoldItem, expected_refusal, file_sha256
from tipeval.eval.judge import REPO_ROOT, Agreement, Judge, JudgeResult, agreement
from tipeval.eval.metrics import hit_at_k, reciprocal_rank
from tipeval.eval.report import judge_failed
from tipeval.llm.base import ChatModel
from tipeval.types import PipelineResult, Usage

SCHEMA_VERSION = 1
RECALL_K = 5
RUN_FILE = "run.json"

AnswerFn = Callable[[str], PipelineResult]


@dataclass(frozen=True, slots=True)
class RunArtifact:
    """A written run: where it lives and what it contains."""

    path: Path
    data: dict[str, Any]


def _usage_dict(usage: Usage) -> dict[str, Any]:
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cost_usd": usage.cost_usd,
    }


def score_item(
    item: GoldItem,
    answer_fn: AnswerFn,
    *,
    retrieval_enabled: bool,
    judge: Judge | None,
) -> dict[str, Any]:
    """Run one gold question through the pipeline and score it.

    A pipeline exception does not abort the run: the record carries ``error``
    and is excluded from the metrics (counted in ``totals.errors``).

    Args:
        item: Gold question.
        answer_fn: The query pipeline.
        retrieval_enabled: False for ``retrieval.mode: none``.
        judge: LLM judge, or None to skip M3/M4.

    Returns:
        The per-question record stored in run.json.
    """
    expects_refusal = expected_refusal(item)
    record: dict[str, Any] = {
        "id": item.id,
        "category": item.category,
        "difficulty": item.difficulty,
        "question": item.question,
        "expected_refusal": expects_refusal,
        "gold_chunk_ids": list(item.supporting_chunk_ids),
    }
    start = time.perf_counter()
    try:
        result = answer_fn(item.question)
    except Exception as exc:  # recorded per question; one failure must not lose the run
        record.update(_error_fields(f"{type(exc).__name__}: {exc}", time.perf_counter() - start))
        return record
    latency_s = time.perf_counter() - start

    passages = sorted(result.passages, key=lambda p: p.rank)
    retrieved_ids = [p.chunk.chunk_id for p in passages]
    gold = set(item.supporting_chunk_ids)
    scores_retrieval = retrieval_enabled and not expects_refusal
    refused = result.decision.is_refusal

    judge_result: JudgeResult | None = None
    if judge is not None:
        judge_result = judge.judge(
            question=item.question,
            gold_answer=item.gold_answer,
            answer=result.answer,
            refused=refused,
            expects_refusal=expects_refusal,
            passages=passages,
            citations=result.citations,
        )
    correctness_score: float | None = None
    total_claims: int | None = None
    unsupported_claims: int | None = None
    if judge_result is not None:
        if judge_result.correctness is not None:
            correctness_score = judge_result.correctness.score
        elif refused and not expects_refusal:
            correctness_score = 0.0  # an unnecessary refusal delivers no correct answer
        faith = judge_result.faithfulness
        if faith is not None and faith.status == "judged":
            total_claims = faith.total_claims
            unsupported_claims = faith.unsupported_claims

    record.update(
        {
            "error": None,
            "decision": result.decision.value,
            "is_refusal": refused,
            "answer": result.answer,
            "citations": list(result.citations),
            "retrieved": [
                {
                    "chunk_id": p.chunk.chunk_id,
                    "rank": p.rank,
                    "score": p.score,
                    "retriever": p.retriever,
                }
                for p in passages
            ],
            "gold_ranks": [p.rank for p in passages if p.chunk.chunk_id in gold],
            "hit_at_5": hit_at_k(retrieved_ids, gold, RECALL_K) if scores_retrieval else None,
            "reciprocal_rank": reciprocal_rank(retrieved_ids, gold) if scores_retrieval else None,
            "gold_in_context": any(c in gold for c in retrieved_ids) if scores_retrieval else None,
            "latency_s": latency_s,
            "timings_ms": dict(result.timings_ms),
            "usage": _usage_dict(result.usage),
            "index_version": result.index_version,
            "prompt_version": result.prompt_version,
            "judge": judge_result.to_dict() if judge_result else None,
            "correctness_score": correctness_score,
            "total_claims": total_claims,
            "unsupported_claims": unsupported_claims,
        }
    )
    return record


def _error_fields(message: str, latency_s: float) -> dict[str, Any]:
    return {
        "error": message,
        "decision": None,
        "is_refusal": None,
        "answer": None,
        "citations": [],
        "retrieved": [],
        "gold_ranks": [],
        "hit_at_5": None,
        "reciprocal_rank": None,
        "gold_in_context": None,
        "latency_s": latency_s,
        "timings_ms": {},
        "usage": _usage_dict(Usage()),
        "index_version": "",
        "prompt_version": "",
        "judge": None,
        "correctness_score": None,
        "total_claims": None,
        "unsupported_claims": None,
    }


def git_commit(cwd: Path = REPO_ROOT) -> str | None:
    """Return ``git rev-parse HEAD`` or None when git or the repository is unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = proc.stdout.strip()
    return commit if proc.returncode == 0 and commit else None


def _single(values: Sequence[str]) -> str | None:
    distinct = sorted({v for v in values if v})
    return distinct[0] if len(distinct) == 1 else None


def _run_dir(out_dir: Path, created: datetime, config_id: str) -> Path:
    base = f"{created.strftime('%Y%m%dT%H%M%SZ')}-{config_id}"
    candidate = out_dir / base
    suffix = 2
    while candidate.exists():
        candidate = out_dir / f"{base}-{suffix}"
        suffix += 1
    return candidate


def run_eval(
    config: ExperimentConfig,
    items: Sequence[GoldItem],
    answer_fn: AnswerFn,
    *,
    judge_model: ChatModel | None = None,
    out_dir: Path = Path("runs"),
    concurrency: int | None = None,
    split: str | None = None,
    dataset_path: Path | None = None,
    human_labels: Mapping[str, str] | None = None,
    labels_path: Path | None = None,
    index_version: str | None = None,
) -> RunArtifact:
    """Evaluate a pipeline on gold items and write ``<out_dir>/<UTC ts>-<config_id>/run.json``.

    Args:
        config: Experiment config (dumped in full into run.json).
        items: Gold questions; records keep this order.
        answer_fn: The query pipeline, called once per question.
        judge_model: Judge chat model; None skips M3/M4. Requires ``config.judge``.
        out_dir: Parent directory of run folders.
        concurrency: Worker threads (default ``config.eval.concurrency``).
        split: Dataset split name (default ``config.eval.split``).
        dataset_path: Split file, hashed into run.json for reproducibility.
        human_labels: Human correctness labels for M6, when available.
        labels_path: Where ``human_labels`` came from (recorded).
        index_version: Index version; defaults to the one reported by the pipeline.

    Returns:
        The written run.
    """
    if not items:
        raise ValueError("no gold items to evaluate")
    judge: Judge | None = None
    if judge_model is not None:
        if config.judge is None:
            raise ValueError("judge_model given but the config has no judge section")
        judge = Judge(
            judge_model,
            correctness_prompt=config.judge.correctness_prompt,
            faithfulness_prompt=config.judge.faithfulness_prompt,
            max_output_tokens=config.judge.model.max_output_tokens,
        )
    retrieval_enabled = config.retrieval.mode != "none"
    workers = concurrency or config.eval.concurrency
    created = datetime.now(UTC)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(
            pool.map(
                lambda item: score_item(
                    item, answer_fn, retrieval_enabled=retrieval_enabled, judge=judge
                ),
                items,
            )
        )
    wall_time_s = time.perf_counter() - started

    seed, n_samples = config.eval.seed, config.eval.bootstrap_samples
    metrics = compute_metrics(
        records, retrieval_enabled=retrieval_enabled, n_samples=n_samples, seed=seed
    )
    by_category = compute_by_category(
        records, retrieval_enabled=retrieval_enabled, n_samples=n_samples, seed=seed
    )

    pipeline_cost = sum(r["usage"]["cost_usd"] for r in records)
    judge_cost = sum((r["judge"] or {}).get("usage", {}).get("cost_usd", 0.0) for r in records)
    validation = (
        agreement({"questions": records}, human_labels)
        if judge is not None and human_labels
        else Agreement(kappa=None, n=0, judge_trusted=None)
    ).to_dict()
    validation["labels_path"] = str(labels_path) if labels_path else None
    validation["labels_sha256"] = (
        file_sha256(labels_path) if labels_path and labels_path.is_file() else None
    )

    prompt_versions: dict[str, str] = {
        "generation": _single([r["prompt_version"] for r in records])
        or Path(config.generation.prompt).stem
    }
    if judge is not None:
        prompt_versions.update(judge.prompt_versions)

    run_dir = _run_dir(out_dir, created, config.config_id)
    run: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_dir.name,
        "created_at": created.isoformat(),
        "experiment_id": config.experiment_id,
        "config_id": config.config_id,
        "config": config.model_dump(mode="json"),
        "index_version": index_version or _single([r["index_version"] for r in records]),
        "prompt_versions": prompt_versions,
        "dataset": {
            "split": split or config.eval.split,
            "path": str(dataset_path) if dataset_path else None,
            "sha256": file_sha256(dataset_path) if dataset_path else None,
            "n_items": len(items),
        },
        "git_commit": git_commit(),
        "eval": {
            "seed": seed,
            "bootstrap_samples": n_samples,
            "concurrency": workers,
            "recall_k": RECALL_K,
            "retrieval_enabled": retrieval_enabled,
        },
        "judge_enabled": judge is not None,
        "judge_model": (
            {"provider": judge.model.provider, "model": judge.model.model} if judge else None
        ),
        "judge_validation": validation,
        "totals": {
            "questions": len(records),
            "errors": sum(1 for r in records if r["error"]),
            "judge_errors": sum(1 for r in records if judge_failed(r)),
            "wall_time_s": wall_time_s,
            "pipeline_cost_usd": pipeline_cost,
            "judge_cost_usd": judge_cost,
            "total_cost_usd": pipeline_cost + judge_cost,
            "input_tokens": sum(r["usage"]["input_tokens"] for r in records),
            "output_tokens": sum(r["usage"]["output_tokens"] for r in records),
        },
        "metrics": metrics,
        "by_category": by_category,
        "questions": records,
    }
    path = write_run(run_dir, run)
    totals = run["totals"]
    error_text = f"{totals['errors']} errors"
    if judge is not None:
        error_text += f", {totals['judge_errors']} judge errors"
    print(
        f"eval {run['run_id']}: {totals['questions']} questions "
        f"({error_text}) in {wall_time_s:.1f} s; "
        f"total cost ${totals['total_cost_usd']:.4f} "
        f"(pipeline ${pipeline_cost:.4f} + judge ${judge_cost:.4f})"
    )
    return RunArtifact(path=path, data=run)


def write_run(run_dir: Path, run: Mapping[str, Any]) -> Path:
    """Write ``run.json`` into ``run_dir`` (created if needed) and return its path."""
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / RUN_FILE
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(run, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def resolve_run_path(path: Path) -> Path:
    """Accept a run directory or a run.json path and return the run.json path."""
    return path / RUN_FILE if path.is_dir() else path


def load_run(path: Path) -> dict[str, Any]:
    """Load a run.json (or the run directory containing it).

    Raises:
        FileNotFoundError: When the file does not exist.
        ValueError: When the schema version is not supported.
    """
    run_path = resolve_run_path(path)
    if not run_path.is_file():
        raise FileNotFoundError(f"run file {run_path} does not exist")
    data: dict[str, Any] = json.loads(run_path.read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"{run_path}: schema_version {data.get('schema_version')!r} is not supported "
            f"(expected {SCHEMA_VERSION})"
        )
    return data
