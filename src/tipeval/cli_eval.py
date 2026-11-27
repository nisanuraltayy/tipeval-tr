"""``tipeval eval ...`` subcommands (FR-14, FR-16..FR-19).

Lane imports (query pipeline, index store, model factory) happen inside the
handlers so ``tipeval eval diff/gate/errors`` work on stored runs without the
database or any model configured.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from tipeval.config import load_config
from tipeval.eval.dataset import DatasetMissingError, file_sha256, load_split, split_path
from tipeval.eval.diff import write_diff_report
from tipeval.eval.errors import classify_errors, format_errors_text, render_errors_html
from tipeval.eval.gate import DEFAULT_GATE_PATH, run_gate
from tipeval.eval.judge import agreement, load_human_labels
from tipeval.eval.report import METRICS, display_metric
from tipeval.eval.runner import load_run, resolve_run_path, run_eval, write_run

DEFAULT_LABELS_PATH = Path("data/labels/human_correctness.jsonl")
DEFAULT_CACHE_PATH = Path(".cache/llm-responses.sqlite")


def register(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Add ``eval run|diff|gate|agreement|errors`` to the top-level parser."""
    parser = subparsers.add_parser("eval", help="Evaluate experiments against the gold set.")
    commands = parser.add_subparsers(dest="eval_command", required=True)

    run = commands.add_parser("run", help="Run the gold set through a configuration (FR-14).")
    run.add_argument("--config", required=True, type=Path, help="Experiment config YAML.")
    run.add_argument("--split", choices=("dev", "test"), help="Default: config eval.split.")
    run.add_argument("--limit", type=int, help="Evaluate only the first N questions.")
    run.add_argument("--dataset-root", type=Path, default=Path("data/dataset"))
    run.add_argument("--out-dir", type=Path, default=Path("runs"))
    run.add_argument(
        "--labels",
        type=Path,
        default=DEFAULT_LABELS_PATH,
        help="Human correctness labels for M6 (used when the file exists).",
    )
    run.add_argument("--index-version", help="Default: latest index version in the store.")
    run.add_argument(
        "--cache", type=Path, default=DEFAULT_CACHE_PATH, help="LLM response cache (ADR-0003)."
    )
    run.add_argument("--no-cache", action="store_true", help="Disable the response cache.")
    run.add_argument("--concurrency", type=int, help="Default: config eval.concurrency.")
    run.set_defaults(func=_cmd_run)

    diff = commands.add_parser("diff", help="HTML comparison of two runs (FR-17).")
    diff.add_argument("run_a", type=Path)
    diff.add_argument("run_b", type=Path)
    diff.add_argument("--out", type=Path, required=True, help="Output HTML file.")
    diff.set_defaults(func=_cmd_diff)

    gate = commands.add_parser("gate", help="CI regression gate (FR-18).")
    gate.add_argument("run", type=Path)
    gate.add_argument("--gate", type=Path, default=DEFAULT_GATE_PATH)
    gate.set_defaults(func=_cmd_gate)

    agree = commands.add_parser("agreement", help="Judge vs human agreement, M6 (FR-16).")
    agree.add_argument("run", type=Path)
    agree.add_argument("--labels", type=Path, default=DEFAULT_LABELS_PATH)
    agree.set_defaults(func=_cmd_agreement)

    errors = commands.add_parser("errors", help="Group failed questions by cause (FR-19).")
    errors.add_argument("run", type=Path)
    errors.add_argument("--html", type=Path, help="Also write an HTML view to this file.")
    errors.set_defaults(func=_cmd_errors)


def _error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


def _cmd_run(args: argparse.Namespace) -> int:
    from tipeval.index.store import IndexStore
    from tipeval.llm.cache import ResponseCache
    from tipeval.llm.factory import make_chat_model
    from tipeval.pipeline import build_pipeline

    config = load_config(args.config)
    split = args.split or config.eval.split
    dataset_path = split_path(split, args.dataset_root)
    try:
        items = load_split(split, args.dataset_root)
    except DatasetMissingError:
        return _error(
            f"{dataset_path} does not exist yet — the gold dataset is built in weeks 4-5 "
            "(see data/dataset/README.md)."
        )
    if args.limit is not None:
        if args.limit <= 0:
            return _error("--limit must be positive")
        items = items[: args.limit]

    cache = None
    if not args.no_cache:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        cache = ResponseCache(args.cache)

    store = None
    index_version = args.index_version
    try:
        if config.retrieval.mode != "none":
            dsn = os.environ.get("DATABASE_URL")
            if not dsn:
                return _error("DATABASE_URL is not set (needed for retrieval)")
            store = IndexStore(dsn)
            index_version = index_version or store.latest_version()
            if index_version is None:
                return _error("no index built yet; run `tipeval index build`")
        pipeline = build_pipeline(config, store=store, index_version=index_version, cache=cache)
        judge_model = make_chat_model(config.judge.model, cache=cache) if config.judge else None
        labels = load_human_labels(args.labels) if args.labels.is_file() else None
        artifact = run_eval(
            config,
            items,
            pipeline.answer,
            judge_model=judge_model,
            out_dir=args.out_dir,
            concurrency=args.concurrency,
            split=split,
            dataset_path=dataset_path,
            human_labels=labels,
            labels_path=args.labels if labels else None,
            index_version=index_version,
        )
    finally:
        if store is not None:
            store.close()
        if cache is not None:
            cache.close()
    for metric in METRICS:
        print(f"  {metric.code:4} {metric.label:32} {display_metric(artifact.data, metric)}")
    print(f"run written to {artifact.path}")
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    diff = write_diff_report(args.run_a, args.run_b, args.out)
    print(
        f"diff written to {args.out}: {len(diff.improved)} improved, "
        f"{len(diff.regressed)} regressed, {len(diff.mixed)} mixed questions"
    )
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    return run_gate(load_run(args.run), args.gate)


def _cmd_agreement(args: argparse.Namespace) -> int:
    if not args.labels.is_file():
        print(f"error: human label file {args.labels} does not exist", file=sys.stderr)
        return 2
    run = load_run(args.run)
    if not run.get("judge_enabled"):
        print("error: this run has no judge results", file=sys.stderr)
        return 2
    result = agreement(run, load_human_labels(args.labels))
    validation = result.to_dict()
    validation["labels_path"] = str(args.labels)
    validation["labels_sha256"] = file_sha256(args.labels)
    run["judge_validation"] = validation
    run_path = resolve_run_path(args.run)
    write_run(run_path.parent, run)
    if result.kappa is None:
        print("no overlap between judged questions and human labels; judge stays unvalidated")
        return 2
    print(f"Cohen kappa (judge vs human) = {result.kappa:.3f} over n = {result.n} questions")
    print("confusion (rows: judge, columns: human):")
    labels = list(result.confusion)
    print("            " + "".join(f"{h:>11}" for h in labels))
    for judge_label in labels:
        counts = "".join(f"{result.confusion[judge_label][h]:>11}" for h in labels)
        print(f"{judge_label:>11} {counts}")
    if result.judge_trusted:
        print(f"judge trusted (kappa >= {result.threshold:.2f}); M3/M4 may be reported")
        return 0
    print(
        f"judge NOT trusted (kappa < {result.threshold:.2f}); M3/M4 are withheld — "
        "fix the judge prompt before reporting them (PRD §4)"
    )
    return 1


def _cmd_errors(args: argparse.Namespace) -> int:
    run = load_run(args.run)
    groups = classify_errors(run)
    print(format_errors_text(run, groups))
    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render_errors_html(run, groups), encoding="utf-8")
        print(f"HTML written to {args.html}")
    return 0
