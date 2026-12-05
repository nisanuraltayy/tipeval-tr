"""Turn draft records into a gold split for ``tipeval eval run``.

Every evidence quote in ``data/dataset/drafts/<split>.draft.jsonl`` is resolved
to the chunks of an index version in the store, so the chunk ids match the
index the eval runs against. The output, ``data/dataset/<split>.jsonl``, holds
chunk ids and the authors' own text only, never the quotes (licence policy,
``data/dataset/AUTHORING.md``).

Usage::

    uv run python scripts/drafts_to_gold.py [--split dev] [--config configs/hybrid.yaml]
    uv run tipeval eval run --config configs/hybrid.yaml --split dev
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from tipeval.config import load_config
from tipeval.eval.dataset import CATEGORIES, DEFAULT_DATASET_ROOT, load_items
from tipeval.eval.drafts import DraftError, drafts_to_gold, load_drafts
from tipeval.pipeline import open_store


def main(argv: Sequence[str] | None = None) -> int:
    """Resolve the quotes against the index and write ``<out-root>/<split>.jsonl``."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--split", default="dev", choices=("dev", "test"))
    parser.add_argument(
        "--drafts", type=Path, default=None, help="Default: <out-root>/drafts/<split>.draft.jsonl."
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--config", type=Path, default=Path("configs/hybrid.yaml"))
    parser.add_argument("--index-version", default=None, help="Default: latest in the store.")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail when a question or gold answer copies a quote verbatim.",
    )
    args = parser.parse_args(argv)
    drafts_path = args.drafts or args.out_root / "drafts" / f"{args.split}.draft.jsonl"

    try:
        drafts = load_drafts(drafts_path)
    except (DraftError, FileNotFoundError) as exc:
        raise SystemExit(f"error: {exc}") from exc

    store = open_store(load_config(args.config))
    if store is None:
        raise SystemExit("error: the config has no index store (retrieval mode none?)")
    try:
        version = args.index_version or store.latest_version()
        if version is None:
            raise SystemExit(
                "error: no index version in the store; run `tipeval index build` first"
            )
        chunks = store.load_chunks(version)
    finally:
        store.close()

    try:
        items, warnings = drafts_to_gold(drafts, chunks)
    except DraftError as exc:
        raise SystemExit(f"error: {exc}") from exc
    for warning in warnings:
        print(f"warning: {warning}")
    if warnings and args.strict:
        raise SystemExit(f"error: {len(warnings)} warnings and --strict is set; nothing written")

    out = args.out_root / f"{args.split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), "utf-8")
    load_items(out)  # fail loudly if the records do not match the gold schema

    categories = Counter(item["category"] for item in items)
    difficulties = Counter(item["difficulty"] for item in items)
    print(f"{len(items)} items -> {out} (index version {version}, {len(chunks)} chunks)")
    print("categories: " + ", ".join(f"{c} {categories.get(c, 0)}" for c in CATEGORIES))
    print(
        "difficulty: "
        + ", ".join(f"{d} {difficulties.get(d, 0)}" for d in ("easy", "medium", "hard"))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
