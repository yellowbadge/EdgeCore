"""Numbered SQL migration runner.

Blueprint §05/§06: "Apply numbered SQL migrations; test fresh installs,
upgrade from prior fixture, interrupted migration rollback, and ledger
reconciliation after restart." Each migration file runs inside its own
transaction so a crash mid-migration leaves the schema at the last fully
applied version, never half-applied.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).resolve().parents[3] / "migrations"
_FILENAME_RE = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")


def _schema_version_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS _schema_migration (
            version     INTEGER PRIMARY KEY,
            filename    TEXT NOT NULL,
            applied_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
        )
        """
    )


def discover_migrations(migrations_dir: Path = MIGRATIONS_DIR) -> list[tuple[int, Path]]:
    found: list[tuple[int, Path]] = []
    for path in sorted(migrations_dir.glob("*.sql")):
        m = _FILENAME_RE.match(path.name)
        if not m:
            raise ValueError(f"Migration filename does not match NNNN_name.sql: {path.name}")
        found.append((int(m.group(1)), path))
    found.sort(key=lambda item: item[0])
    return found


def current_version(conn: sqlite3.Connection) -> int:
    _schema_version_table(conn)
    row = conn.execute("SELECT MAX(version) AS v FROM _schema_migration").fetchone()
    return int(row["v"]) if row["v"] is not None else 0


def migrate(conn: sqlite3.Connection, migrations_dir: Path = MIGRATIONS_DIR) -> list[int]:
    """Apply all migrations newer than the current version. Returns versions applied."""
    _schema_version_table(conn)
    applied: list[int] = []
    at = current_version(conn)
    for version, path in discover_migrations(migrations_dir):
        if version <= at:
            continue
        sql = path.read_text()
        # sqlite3.Cursor.executescript implicitly commits before running and
        # does not participate in our explicit transaction, so statements are
        # split and executed individually to keep the whole file atomic.
        # `--` line comments may themselves contain semicolons (prose), so
        # strip comments line-by-line before splitting on ';'.
        uncommented = "\n".join(
            line.split("--", 1)[0] if "--" in line else line
            for line in sql.splitlines()
        )
        statements = [s.strip() for s in uncommented.split(";") if s.strip()]
        conn.execute("BEGIN")
        try:
            for statement in statements:
                conn.execute(statement)
            conn.execute(
                "INSERT INTO _schema_migration (version, filename) VALUES (?, ?)",
                (version, path.name),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
        applied.append(version)
    return applied
