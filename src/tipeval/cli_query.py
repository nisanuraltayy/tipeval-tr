"""Query-lane subcommands: ``ask`` and ``serve``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tipeval.config import load_config
from tipeval.llm._http import ProviderError
from tipeval.llm.cache import ResponseCache
from tipeval.pipeline import build_pipeline, open_store
from tipeval.types import PipelineResult

DEFAULT_CACHE_PATH = Path(".cache/llm.sqlite")


def format_result(result: PipelineResult) -> str:
    """Render a pipeline result for the terminal.

    Args:
        result: Pipeline output.

    Returns:
        Multi-line text: answer, decision, cited passages, timings and cost.
    """
    lines = [result.answer, "", f"decision: {result.decision.value}"]
    if result.citations:
        lines.append("cited passages:")
        for number in result.citations:
            passage = result.passages[number - 1]
            heading = " > ".join(passage.chunk.heading_path)
            label = f"  [{number}] {passage.chunk.chunk_id}"
            if heading:
                label += f" ({heading})"
            lines.append(f"{label}  score={passage.score:.4f} via {passage.retriever}")
    elif result.passages:
        lines.append(f"retrieved passages: {len(result.passages)} (none cited)")
    timings = ", ".join(f"{step}={ms:.1f}" for step, ms in result.timings_ms.items())
    lines.append(f"timings_ms: {timings}")
    usage = result.usage
    lines.append(
        f"usage: input_tokens={usage.input_tokens} output_tokens={usage.output_tokens} "
        f"cost_usd={usage.cost_usd:.6f}"
    )
    lines.append(
        f"config_id: {result.config_id}  index_version: {result.index_version or '-'}  "
        f"prompt_version: {result.prompt_version}"
    )
    return "\n".join(lines)


def _ask(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    store = open_store(config)
    cache = ResponseCache(Path(args.cache))
    try:
        pipeline = build_pipeline(
            config, store=store, index_version=args.index_version, cache=cache
        )
        result = pipeline.answer(args.question)
    except ProviderError as exc:
        print(f"error: model provider failed: {exc}", file=sys.stderr)
        return 1
    finally:
        cache.close()
        if store is not None:
            store.close()
    print(format_result(result))
    return 0


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    from tipeval.api import create_app

    app = create_app(args.config)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Add the ``ask`` and ``serve`` subcommands.

    Args:
        subparsers: The parent parser's subparsers action.
    """
    ask = subparsers.add_parser("ask", help="Answer one question with an experiment config.")
    ask.add_argument("--config", required=True, help="Experiment config YAML.")
    ask.add_argument("--index-version", default=None, help="Index version (default: the latest).")
    ask.add_argument(
        "--cache", default=str(DEFAULT_CACHE_PATH), help="LLM response cache (SQLite)."
    )
    ask.add_argument("question", help="Question in Turkish.")
    ask.set_defaults(func=_ask)

    serve = subparsers.add_parser("serve", help="Run the demo web server.")
    serve.add_argument("--config", required=True, help="Experiment config YAML.")
    serve.add_argument("--host", default="127.0.0.1", help="Bind address.")
    serve.add_argument("--port", type=int, default=8000, help="Port.")
    serve.set_defaults(func=_serve)
