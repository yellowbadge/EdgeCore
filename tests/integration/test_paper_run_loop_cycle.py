"""Full champion-policy run-loop cycle: propose_decision ->
settle_decision -> reconciled/blocked (run_loop.py)."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime
from pathlib import Path

import pytest

from edgecore.db.connection import connect
from edgecore.db.migrate import migrate
from edgecore.paper.book import cash_paise, create_book, positions
from edgecore.paper.run_loop import propose_decision, settle_decision
from edgecore.paper.session import get_session, list_orders
from edgecore.simulate.engine import BarRow, DecisionContext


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
def book(tmp_path: Path) -> tuple[sqlite3.Connection, str]:
    conn = connect(tmp_path / "paper.sqlite3")
    migrate(conn)
    conn.execute("INSERT INTO instrument (id, exchange) VALUES ('INST1', 'NSE')")
    conn.execute("INSERT INTO instrument (id, exchange) VALUES ('INST2', 'NSE')")
    run_id = _seed_minimal_run(conn, workspace_id="ws-1")
    book_id = create_book(
        conn,
        workspace_id="ws-1",
        champion_run_id=run_id,
        starting_cash_paise=1_000_000_00,
        created_at="2026-02-01T00:00:00Z",
    )
    return conn, book_id


def _bar(price: float, known_at: datetime) -> BarRow:
    return BarRow(raw_open=price, raw_close=price, known_at=known_at)


def test_full_cycle_fills_cleanly_when_affordable(
    book: tuple[sqlite3.Connection, str],
) -> None:
    conn, book_id = book
    decision_session = date(2026, 2, 6)
    execution_session = date(2026, 2, 9)

    def policy(ctx: DecisionContext) -> dict[str, float]:
        return {"INST1": 0.5}

    session_id = propose_decision(
        conn,
        book_id=book_id,
        policy_fn=policy,
        price_lookup={
            ("INST1", decision_session): _bar(100.0, datetime(2026, 2, 6, 10, 0)),
        },
        universe=["INST1"],
        decision_session=decision_session,
        cutoff_at=datetime(2026, 2, 6, 11, 30),
        execution_session=execution_session,
        decision_snapshot_id="snap-1",
        manifest_sha256="deadbeef",
    )

    outcome = settle_decision(
        conn,
        book_id=book_id,
        session_id=session_id,
        execution_session=execution_session,
        price_lookup={
            ("INST1", execution_session): _bar(101.0, datetime(2026, 2, 9, 3, 45)),
        },
        settlement_snapshot_id="snap-1",
        occurred_at="2026-02-09T03:45:00Z",
    )

    assert outcome == "reconciled"
    assert get_session(conn, session_id).state == "reconciled"
    order = list_orders(conn, session_id)[0]
    assert order.status == "filled"
    assert positions(conn, book_id)["INST1"] == order.quantity


def test_missing_open_leaves_order_unfilled_and_reconciles(
    book: tuple[sqlite3.Connection, str],
) -> None:
    conn, book_id = book
    decision_session = date(2026, 2, 6)
    execution_session = date(2026, 2, 9)

    def policy(ctx: DecisionContext) -> dict[str, float]:
        return {"INST1": 0.5}

    session_id = propose_decision(
        conn,
        book_id=book_id,
        policy_fn=policy,
        price_lookup={
            ("INST1", decision_session): _bar(100.0, datetime(2026, 2, 6, 10, 0)),
        },
        universe=["INST1"],
        decision_session=decision_session,
        cutoff_at=datetime(2026, 2, 6, 11, 30),
        execution_session=execution_session,
        decision_snapshot_id="snap-1",
        manifest_sha256="deadbeef",
    )

    outcome = settle_decision(
        conn,
        book_id=book_id,
        session_id=session_id,
        execution_session=execution_session,
        price_lookup={},  # no open print at all for execution_session
        settlement_snapshot_id="snap-1",
        occurred_at="2026-02-09T03:45:00Z",
    )

    assert outcome == "reconciled"
    order = list_orders(conn, session_id)[0]
    assert order.status == "unfilled"
    assert order.reason_code == "missing_open"
    assert positions(conn, book_id) == {}


def test_insufficient_cash_fills_the_affordable_partial_quantity(
    book: tuple[sqlite3.Connection, str],
) -> None:
    conn, book_id = book
    decision_session = date(2026, 2, 6)
    execution_session = date(2026, 2, 9)

    # Target a weight that, at the decision-time price, implies more shares
    # than remain affordable once the price has drifted up by execution.
    def policy(ctx: DecisionContext) -> dict[str, float]:
        return {"INST1": 0.95}

    session_id = propose_decision(
        conn,
        book_id=book_id,
        policy_fn=policy,
        price_lookup={
            ("INST1", decision_session): _bar(100.0, datetime(2026, 2, 6, 10, 0)),
        },
        universe=["INST1"],
        decision_session=decision_session,
        cutoff_at=datetime(2026, 2, 6, 11, 30),
        execution_session=execution_session,
        decision_snapshot_id="snap-1",
        manifest_sha256="deadbeef",
    )
    requested_quantity = list_orders(conn, session_id)[0].quantity

    outcome = settle_decision(
        conn,
        book_id=book_id,
        session_id=session_id,
        execution_session=execution_session,
        price_lookup={
            # Price roughly doubles by execution -- cash can no longer
            # cover the full requested quantity.
            ("INST1", execution_session): _bar(200.0, datetime(2026, 2, 9, 3, 45)),
        },
        settlement_snapshot_id="snap-1",
        occurred_at="2026-02-09T03:45:00Z",
    )

    assert outcome == "reconciled"
    order = list_orders(conn, session_id)[0]
    assert order.status == "filled"
    filled_quantity = positions(conn, book_id)["INST1"]
    assert 0 < filled_quantity < requested_quantity
    assert cash_paise(conn, book_id) >= 0


def test_sell_order_capped_to_current_holdings(book: tuple[sqlite3.Connection, str]) -> None:
    conn, book_id = book
    decision_session_1 = date(2026, 2, 6)
    execution_session_1 = date(2026, 2, 9)

    def buy_policy(ctx: DecisionContext) -> dict[str, float]:
        return {"INST1": 0.5}

    session_1 = propose_decision(
        conn,
        book_id=book_id,
        policy_fn=buy_policy,
        price_lookup={("INST1", decision_session_1): _bar(100.0, datetime(2026, 2, 6, 10, 0))},
        universe=["INST1"],
        decision_session=decision_session_1,
        cutoff_at=datetime(2026, 2, 6, 11, 30),
        execution_session=execution_session_1,
        decision_snapshot_id="snap-1",
        manifest_sha256="deadbeef",
    )
    settle_decision(
        conn,
        book_id=book_id,
        session_id=session_1,
        execution_session=execution_session_1,
        price_lookup={("INST1", execution_session_1): _bar(100.0, datetime(2026, 2, 9, 3, 45))},
        settlement_snapshot_id="snap-1",
        occurred_at="2026-02-09T03:45:00Z",
    )
    held = positions(conn, book_id)["INST1"]

    decision_session_2 = date(2026, 2, 13)
    execution_session_2 = date(2026, 2, 16)

    def sell_policy(ctx: DecisionContext) -> dict[str, float]:
        return {}  # exit fully

    session_2 = propose_decision(
        conn,
        book_id=book_id,
        policy_fn=sell_policy,
        price_lookup={("INST1", decision_session_2): _bar(100.0, datetime(2026, 2, 13, 10, 0))},
        universe=["INST1"],
        decision_session=decision_session_2,
        cutoff_at=datetime(2026, 2, 13, 11, 30),
        execution_session=execution_session_2,
        decision_snapshot_id="snap-1",
        manifest_sha256="deadbeef",
    )
    assert list_orders(conn, session_2)[0].quantity == held

    outcome = settle_decision(
        conn,
        book_id=book_id,
        session_id=session_2,
        execution_session=execution_session_2,
        price_lookup={("INST1", execution_session_2): _bar(100.0, datetime(2026, 2, 16, 3, 45))},
        settlement_snapshot_id="snap-1",
        occurred_at="2026-02-16T03:45:00Z",
    )

    assert outcome == "reconciled"
    assert positions(conn, book_id) == {}
