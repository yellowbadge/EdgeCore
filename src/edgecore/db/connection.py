"""SQLite connection helper: WAL mode, foreign keys on, serialized writes.

Per blueprint §05: "Use SQLite WAL with foreign keys on and serialized ledger
writes." One process owns the write connection; reads can use their own.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path


def connect(db_path: Path) -> sqlite3.Connection:
    """Open a workspace database with the pragmas EdgeCore requires.

    Callers must not open additional write connections to the same file from
    other processes: ledger writes are serialized at the application layer,
    not just by SQLite's locking.
    """
    conn = sqlite3.connect(db_path, isolation_level=None)  # autocommit; txns are explicit
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.row_factory = sqlite3.Row
    return conn
