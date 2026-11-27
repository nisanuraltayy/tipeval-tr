"""``tipeval`` command-line entry point.

The command is ``tipeval``, not ``eval``: ``eval`` is a shell builtin and would
shadow a console script of that name, so FR-14 reads ``tipeval eval run``.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from tipeval import __version__, cli_data, cli_eval, cli_query


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser with every lane's subcommands."""
    parser = argparse.ArgumentParser(
        prog="tipeval",
        description="Turkish medical RAG and evaluation harness (TıpEval-TR).",
    )
    parser.add_argument("--version", action="version", version=f"tipeval {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)
    cli_data.register(subparsers)
    cli_query.register(subparsers)
    cli_eval.register(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        code: int = args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
