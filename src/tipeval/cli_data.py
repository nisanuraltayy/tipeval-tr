"""Data-lane CLI: ``sources validate``, ``db migrate``, ``index build``, ``index list``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from tipeval.config import load_config
from tipeval.db import (
    MIGRATIONS_DIR,
    MigrationError,
    connect,
    database_url,
    discover_migrations,
    migrate,
)
from tipeval.sources.inventory import (
    InventoryError,
    indexable,
    load_inventory,
    permission_counts,
    validate_inventory,
)

DEFAULT_INVENTORY = Path("data/sources/sources.yaml")
DEFAULT_RAW_DIR = Path("data/raw")


def _error(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


def _add_source_paths(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)


def cmd_sources_validate(args: argparse.Namespace) -> int:
    """Print per-permission counts and inventory errors; exit 1 on any error."""
    try:
        entries = load_inventory(args.inventory)
    except InventoryError as exc:
        return _error(str(exc))
    for permission, count in permission_counts(entries).items():
        print(f"{permission:20s} {count}")
    print(f"{'total':20s} {len(entries)}")
    print(f"{'indexable':20s} {len(indexable(entries))}")
    errors = validate_inventory(entries, args.raw_dir)
    for message in errors:
        print(f"error: {message}", file=sys.stderr)
    return 1 if errors else 0


def cmd_db_migrate(args: argparse.Namespace) -> int:
    """Apply pending SQL migrations to ``$DATABASE_URL``."""
    import psycopg

    try:
        migrations = discover_migrations(args.dir)
        conn = connect(database_url())
    except (MigrationError, RuntimeError, psycopg.Error) as exc:
        return _error(str(exc))
    try:
        applied = migrate(conn, migrations)
    except (MigrationError, psycopg.Error) as exc:
        return _error(str(exc))
    finally:
        conn.close()
    for filename in applied:
        print(f"applied {filename}")
    print(f"{len(applied)} applied, {len(migrations) - len(applied)} already up to date")
    return 0


def cmd_index_build(args: argparse.Namespace) -> int:
    """Build (or reuse) the index version for ``--config``."""
    import psycopg

    from tipeval.index.build import build_index
    from tipeval.index.store import IndexStore

    config = load_config(args.config)
    embedder: Any = None
    if config.index.embedding is not None:
        from tipeval.llm.factory import make_embedder

        embedder = make_embedder(config.index.embedding)
    try:
        store = IndexStore(database_url())
    except (RuntimeError, psycopg.Error) as exc:
        return _error(str(exc))
    try:
        version = build_index(
            config,
            inventory_path=args.inventory,
            raw_dir=args.raw_dir,
            store=store,
            embedder=embedder,
        )
    except psycopg.Error as exc:
        return _error(str(exc))
    finally:
        store.close()
    print(version)
    return 0


def cmd_index_list(args: argparse.Namespace) -> int:
    """List index versions, newest first."""
    import psycopg

    from tipeval.index.store import IndexStore

    try:
        store = IndexStore(database_url())
    except (RuntimeError, psycopg.Error) as exc:
        return _error(str(exc))
    try:
        versions = store.list_versions()
    except psycopg.Error as exc:
        return _error(str(exc))
    finally:
        store.close()
    if not versions:
        print("no index versions")
        return 0
    for info in versions:
        index = info.config.get("index") or {}
        chunking = index.get("chunking") or {}
        print(
            f"{info.version}  {info.created_at:%Y-%m-%d %H:%M}  "
            f"chunking={chunking.get('strategy', '?')}  "
            f"embedder={info.config.get('embedder_model_id') or '-'}  "
            f"chunks={info.chunk_count}  embeddings={info.embedding_count}"
        )
    return 0


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add the data-lane subcommands to the ``tipeval`` parser."""
    sources = subparsers.add_parser("sources", help="source inventory (FR-1)")
    sources_sub = sources.add_subparsers(dest="sources_command", required=True)
    validate = sources_sub.add_parser("validate", help="check data/sources/sources.yaml")
    _add_source_paths(validate)
    validate.set_defaults(func=cmd_sources_validate)

    db = subparsers.add_parser("db", help="database schema")
    db_sub = db.add_subparsers(dest="db_command", required=True)
    migrate_parser = db_sub.add_parser("migrate", help="apply migrations/*.sql to $DATABASE_URL")
    migrate_parser.add_argument("--dir", type=Path, default=MIGRATIONS_DIR)
    migrate_parser.set_defaults(func=cmd_db_migrate)

    index = subparsers.add_parser("index", help="versioned chunk/embedding index (FR-4)")
    index_sub = index.add_subparsers(dest="index_command", required=True)
    build = index_sub.add_parser("build", help="parse, chunk, embed and store an index version")
    build.add_argument("--config", type=Path, required=True)
    _add_source_paths(build)
    build.set_defaults(func=cmd_index_build)
    list_parser = index_sub.add_parser("list", help="list index versions")
    list_parser.set_defaults(func=cmd_index_list)
