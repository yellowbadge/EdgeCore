"""Paper session state machine (session.py)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from edgecore.db.connection import connect
from edgecore.db.migrate import migrate
from edgecore.paper.book import create_book
from edgecore.paper.session import (
    OrderIntent,
    PaperLedgerError,
    commit_decision,
    get_session,
    list_orders,
    open_session,
    reconcile_session,
    record_fill,
    resolve_order,
    start_awaiting_execution,
)


def _seed_minimal_run(conn: sqlite3.Connection, *, workspace_id: str) -> str:
    """Insert the minimal FK chain `run` requires. Mirrors the helper in
    test_paper_book.py; duplicated rather than imported to keep each test
    file self-contained, matching this project's existing test style."""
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
def book(tmp_path: Path) -> tuple[sqlite3.Connection, str]:
    conn = connect(tmp_path / "paper.sqlite3")
    migrate(conn)
    conn.execute(
        "INSERT INTO instrument (id, exchange) VALUES ('INST1', 'NSE')"
    )
    run_id = _seed_minimal_run(conn, workspace_id="ws-1")
    book_id = create_book(
        conn,
        workspace_id="ws-1",
        champion_run_id=run_id,
        starting_cash_paise=1_000_000_00,
        created_at="2026-02-01T00:00:00Z",
    )
    return conn, book_id


def _open(conn: sqlite3.Connection, book_id: str) -> str:
    return open_session(
        conn,
        book_id=book_id,
        decision_session="2026-02-02",
        cutoff_at="2026-02-02T11:30:00Z",
        execution_session="2026-02-03",
        decision_snapshot_id="snap-1",
        manifest_sha256="deadbeef",
    )


def test_open_session_starts_in_draft(book: tuple[sqlite3.Connection, str]) -> None:
    conn, book_id = book
    session_id = _open(conn, book_id)
    assert get_session(conn, session_id).state == "draft"


def test_commit_decision_allows_zero_orders(book: tuple[sqlite3.Connection, str]) -> None:
    conn, book_id = book
    session_id = _open(conn, book_id)
    order_ids = commit_decision(conn, session_id, [], committed_at="2026-02-02T11:30:00Z")
    assert order_ids == []
    assert get_session(conn, session_id).state == "decision_committed"


def test_commit_decision_creates_proposed_orders(book: tuple[sqlite3.Connection, str]) -> None:
    conn, book_id = book
    session_id = _open(conn, book_id)
    order_ids = commit_decision(
        conn,
        session_id,
        [OrderIntent(instrument_id="INST1", side="buy", quantity=10)],
        committed_at="2026-02-02T11:30:00Z",
    )
    orders = list_orders(conn, session_id)
    assert [o.id for o in orders] == order_ids
    assert orders[0].status == "proposed"
    assert orders[0].quantity == 10


def test_double_commit_is_rejected(book: tuple[sqlite3.Connection, str]) -> None:
    conn, book_id = book
    session_id = _open(conn, book_id)
    commit_decision(conn, session_id, [], committed_at="2026-02-02T11:30:00Z")
    with pytest.raises(PaperLedgerError):
        commit_decision(conn, session_id, [], committed_at="2026-02-02T11:31:00Z")


def test_record_fill_updates_ledger_and_order_status(
    book: tuple[sqlite3.Connection, str],
) -> None:
    conn, book_id = book
    session_id = _open(conn, book_id)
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

    from edgecore.paper.book import cash_paise, positions

    assert positions(conn, book_id) == {"INST1": 10}
    assert cash_paise(conn, book_id) == 1_000_000_00 - 10 * 100_00 - 5_00
    assert list_orders(conn, session_id)[0].status == "filled"


def test_record_fill_rejects_non_positive_quantity(
    book: tuple[sqlite3.Connection, str],
) -> None:
    conn, book_id = book
    session_id = _open(conn, book_id)
    (order_id,) = commit_decision(
        conn,
        session_id,
        [OrderIntent(instrument_id="INST1", side="buy", quantity=10)],
        committed_at="2026-02-02T11:30:00Z",
    )
    start_awaiting_execution(conn, session_id)
    with pytest.raises(PaperLedgerError):
        record_fill(
            conn,
            book_id=book_id,
            session_id=session_id,
            order_id=order_id,
            instrument_id="INST1",
            side="buy",
            execution_ref="exec-1",
            quantity=0,
            price_paise=100_00,
            fee_paise=0,
            filled_at="2026-02-03T03:45:00Z",
        )


def test_reconcile_session_with_zero_orders_reconciles(
    book: tuple[sqlite3.Connection, str],
) -> None:
    conn, book_id = book
    session_id = _open(conn, book_id)
    commit_decision(conn, session_id, [], committed_at="2026-02-02T11:30:00Z")
    start_awaiting_execution(conn, session_id)

    outcome = reconcile_session(
        conn, session_id, settlement_snapshot_id="snap-1", occurred_at="2026-02-03T04:00:00Z"
    )

    assert outcome == "reconciled"
    assert get_session(conn, session_id).state == "reconciled"
    assert get_session(conn, session_id).settlement_snapshot_id == "snap-1"


def test_reconcile_session_with_all_orders_filled_reconciles(
    book: tuple[sqlite3.Connection, str],
) -> None:
    conn, book_id = book
    session_id = _open(conn, book_id)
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

    outcome = reconcile_session(
        conn, session_id, settlement_snapshot_id="snap-1", occurred_at="2026-02-03T04:00:00Z"
    )

    assert outcome == "reconciled"


def test_reconcile_session_with_unresolved_order_blocks(
    book: tuple[sqlite3.Connection, str],
) -> None:
    conn, book_id = book
    session_id = _open(conn, book_id)
    commit_decision(
        conn,
        session_id,
        [OrderIntent(instrument_id="INST1", side="buy", quantity=10)],
        committed_at="2026-02-02T11:30:00Z",
    )
    start_awaiting_execution(conn, session_id)
    # No fill is recorded against the proposed order -- settlement data
    # arrived but this order was never accounted for.

    outcome = reconcile_session(
        conn, session_id, settlement_snapshot_id="snap-1", occurred_at="2026-02-03T04:00:00Z"
    )

    assert outcome == "blocked"
    assert get_session(conn, session_id).state == "blocked"


def test_reconcile_session_with_explicitly_unfilled_order_reconciles(
    book: tuple[sqlite3.Connection, str],
) -> None:
    conn, book_id = book
    session_id = _open(conn, book_id)
    (order_id,) = commit_decision(
        conn,
        session_id,
        [OrderIntent(instrument_id="INST1", side="buy", quantity=10)],
        committed_at="2026-02-02T11:30:00Z",
    )
    start_awaiting_execution(conn, session_id)
    conn.execute(
        "UPDATE paper_order SET status = 'unfilled', reason_code = 'cash_capped' WHERE id = ?",
        (order_id,),
    )

    outcome = reconcile_session(
        conn, session_id, settlement_snapshot_id="snap-1", occurred_at="2026-02-03T04:00:00Z"
    )

    assert outcome == "reconciled"


def test_resolve_order_marks_unfilled_with_reason(book: tuple[sqlite3.Connection, str]) -> None:
    conn, book_id = book
    session_id = _open(conn, book_id)
    (order_id,) = commit_decision(
        conn,
        session_id,
        [OrderIntent(instrument_id="INST1", side="buy", quantity=10)],
        committed_at="2026-02-02T11:30:00Z",
    )
    start_awaiting_execution(conn, session_id)

    resolve_order(conn, order_id, status="unfilled", reason_code="missing_open")

    order = list_orders(conn, session_id)[0]
    assert order.status == "unfilled"
    assert order.reason_code == "missing_open"


def test_resolve_order_rejects_invalid_status(book: tuple[sqlite3.Connection, str]) -> None:
    conn, book_id = book
    session_id = _open(conn, book_id)
    (order_id,) = commit_decision(
        conn,
        session_id,
        [OrderIntent(instrument_id="INST1", side="buy", quantity=10)],
        committed_at="2026-02-02T11:30:00Z",
    )
    start_awaiting_execution(conn, session_id)

    with pytest.raises(PaperLedgerError):
        resolve_order(conn, order_id, status="filled", reason_code="not_allowed_here")
