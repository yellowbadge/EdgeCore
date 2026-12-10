"""Paper book creation and ledger projection (book.py)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from edgecore.db.connection import connect
from edgecore.db.migrate import migrate
from edgecore.paper.book import PaperLedgerError, cash_paise, create_book, get_book, positions


def _seed_minimal_run(conn: sqlite3.Connection, *, workspace_id: str) -> str:
    """Insert the minimal FK chain `run` requires: workspace -> dataset_snapshot
    -> experiment -> experiment_spec -> run. Values are placeholders; only
    their existence (for foreign-key satisfaction) matters to these tests."""
    conn.execute(
        "INSERT INTO workspace (id, name, created_at) VALUES (?, 'ws', '2026-01-01T00:00:00Z')",
        (workspace_id,),
    )
    conn.execute(
        """
        INSERT INTO dataset_snapshot
            (id, workspace_id, manifest_sha256, schema_version, source, license_ref,
             allow_export, valid_from, valid_to, cutoff_policy, validation_status, created_at)
        VALUES ('snap-1', ?, 'deadbeef', 'v1', 'synthetic', 'internal-synthetic', 1,
                '2026-01-01', '2026-01-10', 'post_close_17:30_utc', 'passed',
                '2026-01-01T00:00:00Z')
        """,
        (workspace_id,),
    )
    conn.execute(
        "INSERT INTO experiment (id, workspace_id, title, created_at) "
        "VALUES ('exp-1', ?, 'test experiment', '2026-01-01T00:00:00Z')",
        (workspace_id,),
    )
    conn.execute(
        """
        INSERT INTO experiment_spec (id, experiment_id, snapshot_id, config_json, spec_sha256)
        VALUES ('spec-1', 'exp-1', 'snap-1', '{}', 'cafebabe')
        """
    )
    conn.execute(
        """
        INSERT INTO run (id, spec_id, attempt_no, status, code_revision,
                          environment_sha256, queued_at)
        VALUES ('run-1', 'spec-1', 1, 'succeeded', 'rev1', 'envsha', '2026-01-01T00:00:00Z')
        """
    )
    return "run-1"


@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    connection = connect(tmp_path / "paper.sqlite3")
    migrate(connection)
    return connection


def test_create_book_writes_opening_balance(conn: sqlite3.Connection) -> None:
    run_id = _seed_minimal_run(conn, workspace_id="ws-1")
    book_id = create_book(
        conn,
        workspace_id="ws-1",
        champion_run_id=run_id,
        starting_cash_paise=1_000_000_00,
        created_at="2026-02-01T00:00:00Z",
    )

    book = get_book(conn, book_id)
    assert book.status == "active"
    assert book.starting_cash_paise == 1_000_000_00
    assert cash_paise(conn, book_id) == 1_000_000_00
    assert positions(conn, book_id) == {}


def test_create_book_rejects_negative_cash(conn: sqlite3.Connection) -> None:
    run_id = _seed_minimal_run(conn, workspace_id="ws-1")
    with pytest.raises(PaperLedgerError):
        create_book(
            conn,
            workspace_id="ws-1",
            champion_run_id=run_id,
            starting_cash_paise=-1,
            created_at="2026-02-01T00:00:00Z",
        )


def test_get_book_unknown_id_raises(conn: sqlite3.Connection) -> None:
    with pytest.raises(PaperLedgerError):
        get_book(conn, "does-not-exist")
