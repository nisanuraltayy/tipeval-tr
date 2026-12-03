"""Write the pilot questions as a stand-in gold split for ``tipeval eval run``.

Gold chunk ids are resolved against the chunks of an index version in the
store, so they match the index the eval runs against. The output goes to a
separate dataset root (``data/pilot/eval``), never into ``data/dataset/``.

Usage::

    uv run python scripts/pilot_to_gold.py [--config configs/hybrid.yaml] [--index-version V]
    uv run tipeval eval run --config configs/hybrid.yaml --dataset-root data/pilot/eval --split dev
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from tipeval.config import load_config
from tipeval.eval.dataset import load_items
from tipeval.eval.pilot import DEFAULT_PILOT_PATH, load_questions, pilot_gold_items, resolve_gold
from tipeval.pipeline import open_store


def main(argv: Sequence[str] | None = None) -> int:
    """Resolve gold chunks against the index and write ``<out-root>/<split>.jsonl``."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--config", type=Path, default=Path("configs/hybrid.yaml"))
    parser.add_argument("--index-version", default=None, help="Default: latest in the store.")
    parser.add_argument("--questions", type=Path, default=DEFAULT_PILOT_PATH)
    parser.add_argument("--out-root", type=Path, default=Path("data/pilot/eval"))
    parser.add_argument("--split", default="dev")
    args = parser.parse_args(argv)

    store = open_store(load_config(args.config))
    if store is None:
        raise SystemExit("the config has no index store (retrieval mode none?)")
    try:
        version = args.index_version or store.latest_version()
        if version is None:
            raise SystemExit("no index version in the store; run `tipeval index build` first")
        chunks = store.load_chunks(version)
    finally:
        store.close()
    questions = load_questions(args.questions)
    items = pilot_gold_items(questions, resolve_gold(questions, chunks))
    out = args.out_root / f"{args.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")
    load_items(out)  # fail loudly if the records do not match the gold schema
    print(f"{len(items)} items -> {out} (index version {version}, {len(chunks)} chunks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
