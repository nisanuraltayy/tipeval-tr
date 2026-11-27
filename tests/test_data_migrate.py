"""Tests for `tipeval db migrate` ordering and tracking, against a fake connection."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from tipeval.db import MIGRATIONS_DIR, Migration, MigrationError, discover_migrations, migrate


class _Result:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


class FakeConnection:
    """Records executed SQL and emulates schema_migrations with transactional rollback."""

    def __init__(self, fail_on: str | None = None) -> None:
        self.tracking: dict[str, str] = {}
        self.executed: list[str] = []
        self.applied_scripts: list[str] = []
        self.fail_on = fail_on
        self.transactions = 0

    def execute(self, query: str | bytes, params: tuple[Any, ...] | None = None) -> _Result:
        text = query.decode("utf-8") if isinstance(query, bytes) else query
        self.executed.append(text)
        if text.startswith("SELECT filename, checksum FROM schema_migrations"):
            return _Result(sorted(self.tracking.items()))
        if text.startswith("INSERT INTO schema_migrations"):
            assert params is not None
            filename, checksum = params
            self.tracking[filename] = checksum
            return _Result([])
        if isinstance(query, bytes):  # a migration script
            if self.fail_on is not None and self.fail_on in text:
                raise RuntimeError("syntax error")
            self.applied_scripts.append(text)
        return _Result([])

    @contextmanager
    def transaction(self) -> Iterator[None]:
        self.transactions += 1
        tracking, scripts = dict(self.tracking), list(self.applied_scripts)
        try:
            yield
        except BaseException:
            self.tracking, self.applied_scripts = tracking, scripts
            raise


def _write(directory: Path, files: dict[str, str]) -> Path:
    directory.mkdir(exist_ok=True)
    for name, sql in files.items():
        (directory / name).write_text(sql, encoding="utf-8")
    return directory


def test_discover_sorts_by_name(tmp_path: Path) -> None:
    directory = _write(tmp_path / "m", {"0002_b.sql": "B;", "0010_c.sql": "C;", "0001_a.sql": "A;"})
    (directory / "README.txt").write_text("ignored", encoding="utf-8")
    assert [m.filename for m in discover_migrations(directory)] == [
        "0001_a.sql",
        "0002_b.sql",
        "0010_c.sql",
    ]


@pytest.mark.parametrize(
    "files",
    [{"init.sql": "A;"}, {"0001_a.sql": "A;", "0001_b.sql": "B;"}, {"0001_Bad.sql": "A;"}],
)
def test_discover_rejects_bad_names(tmp_path: Path, files: dict[str, str]) -> None:
    with pytest.raises(MigrationError):
        discover_migrations(_write(tmp_path / "m", files))


def test_migrate_applies_in_order_and_tracks(tmp_path: Path) -> None:
    migrations = discover_migrations(
        _write(tmp_path / "m", {"0002_b.sql": "-- two", "0001_a.sql": "-- one"})
    )
    conn = FakeConnection()
    assert migrate(conn, migrations) == ["0001_a.sql", "0002_b.sql"]
    assert conn.applied_scripts == ["-- one", "-- two"]
    assert conn.tracking == {m.filename: m.checksum for m in migrations}
    assert conn.executed[0].startswith("CREATE TABLE IF NOT EXISTS schema_migrations")
    assert conn.transactions == 2
    assert any("pg_advisory_xact_lock" in sql for sql in conn.executed)

    # Second run is a no-op.
    assert migrate(conn, migrations) == []
    assert conn.applied_scripts == ["-- one", "-- two"]


def test_migrate_applies_only_new_files(tmp_path: Path) -> None:
    conn = FakeConnection()
    migrate(conn, [Migration("0001_a.sql", "-- one")])
    applied = migrate(conn, [Migration("0001_a.sql", "-- one"), Migration("0002_b.sql", "-- two")])
    assert applied == ["0002_b.sql"]
    assert conn.applied_scripts == ["-- one", "-- two"]


def test_failed_migration_is_rolled_back(tmp_path: Path) -> None:
    conn = FakeConnection(fail_on="BROKEN")
    migrations = [Migration("0001_a.sql", "-- one"), Migration("0002_b.sql", "BROKEN")]
    with pytest.raises(RuntimeError):
        migrate(conn, migrations)
    assert list(conn.tracking) == ["0001_a.sql"]
    assert conn.applied_scripts == ["-- one"]


def test_edited_applied_migration_is_an_error() -> None:
    conn = FakeConnection()
    migrate(conn, [Migration("0001_a.sql", "-- one")])
    with pytest.raises(MigrationError, match="changed after it was applied"):
        migrate(conn, [Migration("0001_a.sql", "-- one, edited")])


def test_unknown_applied_migration_is_an_error() -> None:
    conn = FakeConnection()
    migrate(conn, [Migration("0001_a.sql", "-- one"), Migration("0002_b.sql", "-- two")])
    with pytest.raises(MigrationError, match=r"missing locally: 0002_b\.sql"):
        migrate(conn, [Migration("0001_a.sql", "-- one")])


def test_repository_migrations_define_the_index_schema() -> None:
    migrations = discover_migrations(MIGRATIONS_DIR)
    assert migrations[0].filename == "0001_init.sql"
    sql = migrations[0].sql
    for fragment in (
        "CREATE EXTENSION IF NOT EXISTS vector",
        "CREATE TABLE index_versions",
        "CREATE TABLE chunks",
        "heading_path  text[]",
        "CREATE TABLE chunk_embeddings",
        "embedding     vector NOT NULL",
        "PRIMARY KEY (index_version, chunk_id)",
    ):
        assert fragment in sql
