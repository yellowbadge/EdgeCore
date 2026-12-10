"""Research API over the paper ledger (UI-01)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from edgecore.api.main import create_app
from edgecore.db.connection import connect
from edgecore.db.migrate import migrate
from edgecore.paper.book import create_book
from edgecore.paper.session import (
    OrderIntent,
    commit_decision,
    open_session,
    record_fill,
    start_awaiting_execution,
)


def _seed_minimal_run(conn: sqlite3.Connection, *, workspace_id: str) -> str:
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
def seeded_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "paper.sqlite3"
    conn = connect(db_path)
    migrate(conn)
    conn.execute("INSERT INTO instrument (id, exchange) VALUES ('INST1', 'NSE')")
    run_id = _seed_minimal_run(conn, workspace_id="ws-1")
    book_id = create_book(
        conn,
        workspace_id="ws-1",
        champion_run_id=run_id,
        starting_cash_paise=1_000_000_00,
        created_at="2026-02-01T00:00:00Z",
    )
    session_id = open_session(
        conn,
        book_id=book_id,
        decision_session="2026-02-02",
        cutoff_at="2026-02-02T11:30:00Z",
        execution_session="2026-02-03",
        decision_snapshot_id="snap-1",
        manifest_sha256="deadbeef",
    )
    (order_id,) = commit_decision(
        conn,
        session_id,
        [OrderIntent(instrument_id="INST1", side="buy", quantity=10)],
        committed_at="2026-02-02T11:30:00Z",
    )
    start_awaiting_execution(conn, session_id)
    record_fill(
        conn,
        book_id=book_id,
        session_id=session_id,
        order_id=order_id,
        instrument_id="INST1",
        side="buy",
        execution_ref="exec-1",
        quantity=10,
        price_paise=100_00,
        fee_paise=5_00,
        filled_at="2026-02-03T03:45:00Z",
    )
    conn.close()
    return db_path


def test_list_books_returns_cash_and_positions(seeded_db: Path) -> None:
    client = TestClient(create_app(seeded_db))
    response = client.get("/paper/books", params={"workspace_id": "ws-1"})
    assert response.status_code == 200
    books = response.json()
    assert len(books) == 1
    assert books[0]["positions"] == {"INST1": 10}
    assert books[0]["cash_paise"] == 1_000_000_00 - 10 * 100_00 - 5_00


def test_get_book_not_found_is_404(seeded_db: Path) -> None:
    client = TestClient(create_app(seeded_db))
    response = client.get("/paper/books/does-not-exist")
    assert response.status_code == 404


def test_list_sessions_includes_orders(seeded_db: Path) -> None:
    client = TestClient(create_app(seeded_db))
    books = client.get("/paper/books", params={"workspace_id": "ws-1"}).json()
    book_id = books[0]["id"]

    response = client.get(f"/paper/books/{book_id}/sessions")
    assert response.status_code == 200
    sessions = response.json()
    assert len(sessions) == 1
    assert sessions[0]["state"] == "awaiting_execution_data"
    assert sessions[0]["orders"][0]["status"] == "filled"


def test_get_session_not_found_is_404(seeded_db: Path) -> None:
    client = TestClient(create_app(seeded_db))
    response = client.get("/paper/sessions/does-not-exist")
    assert response.status_code == 404
