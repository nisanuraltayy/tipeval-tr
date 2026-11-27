"""Database connection and SQL migrations (``tipeval db migrate``).

Migrations are the ``migrations/NNNN_name.sql`` files, applied in file-name
order. Each file runs in its own transaction together with its row in
``schema_migrations``, so a failing migration leaves no trace. An applied file
whose content changed afterwards is an error: write a new migration instead.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MIGRATIONS_DIR = Path(__file__).resolve().parents[2] / "migrations"
DATABASE_URL_ENV = "DATABASE_URL"

_MIGRATION_NAME = re.compile(r"^\d{4}_[a-z0-9_]+\.sql$")
# Serialises concurrent `db migrate` runs (arbitrary constant key).
_ADVISORY_LOCK_KEY = 7_302_291_744

_CREATE_TRACKING = (
    "CREATE TABLE IF NOT EXISTS schema_migrations ("
    "filename text PRIMARY KEY, "
    "checksum text NOT NULL, "
    "applied_at timestamptz NOT NULL DEFAULT now())"
)


class MigrationError(RuntimeError):
    """Migrations are malformed or diverge from what the database recorded."""


@dataclass(frozen=True, slots=True)
class Migration:
    """One migration file."""

    filename: str
    sql: str

    @property
    def checksum(self) -> str:
        """sha256 of the file content, recorded when applied."""
        return hashlib.sha256(self.sql.encode("utf-8")).hexdigest()


def database_url() -> str:
    """Return ``$DATABASE_URL``.

    Raises:
        RuntimeError: The variable is unset or empty.
    """
    dsn = os.environ.get(DATABASE_URL_ENV, "").strip()
    if not dsn:
        raise RuntimeError(f"{DATABASE_URL_ENV} is not set")
    return dsn


def connect(dsn: str) -> Any:
    """Open an autocommit psycopg connection without server-side prepared statements.

    Prepared statements are disabled so Supabase's transaction-mode pooler works.
    """
    import psycopg

    return psycopg.connect(dsn, autocommit=True, prepare_threshold=None)


def discover_migrations(directory: Path) -> list[Migration]:
    """Load migration files in apply order.

    Args:
        directory: Folder with ``NNNN_name.sql`` files.

    Returns:
        Migrations sorted by file name.

    Raises:
        MigrationError: A ``.sql`` file is misnamed or two files share a number.
    """
    migrations: list[Migration] = []
    seen_numbers: set[str] = set()
    for path in sorted(directory.glob("*.sql")):
        if not _MIGRATION_NAME.match(path.name):
            raise MigrationError(f"migration file name must look like 0001_name.sql: {path.name}")
        number = path.name[:4]
        if number in seen_numbers:
            raise MigrationError(f"two migrations share number {number}")
        seen_numbers.add(number)
        migrations.append(Migration(filename=path.name, sql=path.read_text(encoding="utf-8")))
    return migrations


def migrate(conn: Any, migrations: Sequence[Migration]) -> list[str]:
    """Apply pending migrations in order.

    Args:
        conn: Autocommit psycopg connection (or a compatible double exposing
            ``execute(query, params) -> cursor`` and ``transaction()``).
        migrations: Output of ``discover_migrations``.

    Returns:
        File names applied by this call (empty when up to date).

    Raises:
        MigrationError: An applied file changed, or the database records a
            migration that no longer exists locally.
    """
    conn.execute(_CREATE_TRACKING)
    known = {migration.filename for migration in migrations}
    unknown = sorted(set(_applied_checksums(conn)) - known)
    if unknown:
        raise MigrationError(f"database has migrations missing locally: {', '.join(unknown)}")
    applied_now: list[str] = []
    for migration in migrations:
        with conn.transaction():
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (_ADVISORY_LOCK_KEY,))
            applied = _applied_checksums(conn)
            recorded = applied.get(migration.filename)
            if recorded is not None:
                if recorded != migration.checksum:
                    raise MigrationError(
                        f"{migration.filename} changed after it was applied; "
                        "add a new migration instead of editing it"
                    )
                continue
            conn.execute(migration.sql.encode("utf-8"))
            conn.execute(
                "INSERT INTO schema_migrations (filename, checksum) VALUES (%s, %s)",
                (migration.filename, migration.checksum),
            )
            applied_now.append(migration.filename)
    return applied_now


def _applied_checksums(conn: Any) -> dict[str, str]:
    rows = conn.execute("SELECT filename, checksum FROM schema_migrations").fetchall()
    return {str(filename): str(checksum) for filename, checksum in rows}
