"""Fresh-install, re-run idempotency, and interrupted-migration behavior.

Blueprint §06 test matrix: "test fresh installs, upgrade from prior fixture,
interrupted migration rollback, and ledger reconciliation after restart."
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from edgecore.db.connection import connect
from edgecore.db.migrate import current_version, discover_migrations, migrate

EXPECTED_TABLES = {
    "workspace", "instrument", "instrument_symbol", "dataset_snapshot",
    "dataset_asset", "validation_issue", "experiment", "experiment_spec",
    "run", "run_event", "job", "artifact", "comparison", "comparison_member",
    "metric", "paper_book", "paper_session", "paper_order", "paper_fill",
    "ledger_entry", "export",
}


def _table_names(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    return {r["name"] for r in rows}


def test_fresh_install_creates_all_tables(tmp_path: Path) -> None:
    conn = connect(tmp_path / "fresh.sqlite3")
    applied = migrate(conn)
    assert applied == [1]
    assert EXPECTED_TABLES <= _table_names(conn)
    assert current_version(conn) == 1


def test_rerun_is_idempotent(tmp_path: Path) -> None:
    conn = connect(tmp_path / "rerun.sqlite3")
    migrate(conn)
    assert migrate(conn) == []  # nothing left to apply


def test_foreign_keys_enforced(tmp_path: Path) -> None:
    conn = connect(tmp_path / "fk.sqlite3")
    migrate(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO instrument_symbol "
            "(instrument_id, symbol, effective_from, known_at) VALUES (?, ?, ?, ?)",
            ("does-not-exist", "FOO", "2026-01-01", "2026-01-01T00:00:00Z"),
        )


def test_interrupted_migration_leaves_no_partial_schema(tmp_path: Path) -> None:
    """A migration file with a trailing bad statement must not leave half-applied DDL."""
    migrations_dir = tmp_path / "migrations"
    migrations_dir.mkdir()
    (migrations_dir / "0001_ok.sql").write_text(
        "CREATE TABLE a (id TEXT PRIMARY KEY);"
    )
    (migrations_dir / "0002_broken.sql").write_text(
        "CREATE TABLE b (id TEXT PRIMARY KEY); CREATE TABLE b_again_bad_syntax ("
    )

    conn = connect(tmp_path / "interrupted.sqlite3")
    with pytest.raises(sqlite3.OperationalError):
        migrate(conn, migrations_dir=migrations_dir)  # 0001 commits, 0002 fails mid-file

    names = _table_names(conn)
    assert "a" in names
    assert "b" not in names  # 0002's transaction must have rolled back fully
    assert current_version(conn) == 1


def test_migration_filenames_are_well_formed() -> None:
    discovered = discover_migrations()
    assert discovered, "expected at least one migration in migrations/"
    versions = [v for v, _ in discovered]
    assert versions == sorted(versions)
    assert len(versions) == len(set(versions)), "duplicate migration version numbers"
