"""Champion-policy run loop -- propose_decision only (run_loop.py).

settle_decision is exercised in tests/integration/test_paper_run_loop.py
once _resolve_order_outcome (TODO(human)) is implemented.
"""

from __future__ import annotations

import sqlite3
from datetime import date, datetime
from pathlib import Path

import pytest

from edgecore.db.connection import connect
from edgecore.db.migrate import migrate
from edgecore.paper.book import cash_paise, create_book
from edgecore.paper.run_loop import propose_decision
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


def _bar(close: float, known_at: datetime) -> BarRow:
    return BarRow(raw_open=close, raw_close=close, known_at=known_at)


def test_propose_decision_sizes_orders_from_weights(book: tuple[sqlite3.Connection, str]) -> None:
    conn, book_id = book
    decision_session = date(2026, 2, 6)
    cutoff_at = datetime(2026, 2, 6, 11, 30)
    price_lookup = {
        ("INST1", decision_session): _bar(100.0, datetime(2026, 2, 6, 10, 0)),
        ("INST2", decision_session): _bar(50.0, datetime(2026, 2, 6, 10, 0)),
    }

    def policy(ctx: DecisionContext) -> dict[str, float]:
        assert ctx.cash_paise == cash_paise(conn, book_id)
        return {"INST1": 0.5, "INST2": 0.3}

    session_id = propose_decision(
        conn,
        book_id=book_id,
        policy_fn=policy,
        price_lookup=price_lookup,
        universe=["INST1", "INST2"],
        decision_session=decision_session,
        cutoff_at=cutoff_at,
        execution_session=date(2026, 2, 9),
        decision_snapshot_id="snap-1",
        manifest_sha256="deadbeef",
    )

    assert get_session(conn, session_id).state == "awaiting_execution_data"
    orders = {o.instrument_id: o for o in list_orders(conn, session_id)}
    # nav == cash (no existing positions) == 1_000_000_00
    assert orders["INST1"].side == "buy"
    assert orders["INST1"].quantity == int(0.5 * 1_000_000_00 // 10_000)  # price_paise = 10_000
    assert orders["INST2"].side == "buy"
    assert orders["INST2"].quantity == int(0.3 * 1_000_000_00 // 5_000)  # price_paise = 5_000


def test_propose_decision_only_orders_nonzero_deltas(
    book: tuple[sqlite3.Connection, str],
) -> None:
    conn, book_id = book
    decision_session = date(2026, 2, 6)
    cutoff_at = datetime(2026, 2, 6, 11, 30)
    price_lookup = {
        ("INST1", decision_session): _bar(100.0, datetime(2026, 2, 6, 10, 0)),
    }

    def no_trade_policy(ctx: DecisionContext) -> dict[str, float]:
        return {}

    session_id = propose_decision(
        conn,
        book_id=book_id,
        policy_fn=no_trade_policy,
        price_lookup=price_lookup,
        universe=["INST1"],
        decision_session=decision_session,
        cutoff_at=cutoff_at,
        execution_session=date(2026, 2, 9),
        decision_snapshot_id="snap-1",
        manifest_sha256="deadbeef",
    )

    assert list_orders(conn, session_id) == []
    assert get_session(conn, session_id).state == "awaiting_execution_data"


def test_propose_decision_ignores_data_after_cutoff(
    book: tuple[sqlite3.Connection, str],
) -> None:
    conn, book_id = book
    decision_session = date(2026, 2, 6)
    cutoff_at = datetime(2026, 2, 6, 11, 30)
    price_lookup = {
        # known_at is after cutoff_at -- the policy must not be able to size
        # against this price.
        ("INST1", decision_session): _bar(100.0, datetime(2026, 2, 6, 12, 0)),
    }

    def policy(ctx: DecisionContext) -> dict[str, float]:
        return {"INST1": 0.5}

    session_id = propose_decision(
        conn,
        book_id=book_id,
        policy_fn=policy,
        price_lookup=price_lookup,
        universe=["INST1"],
        decision_session=decision_session,
        cutoff_at=cutoff_at,
        execution_session=date(2026, 2, 9),
        decision_snapshot_id="snap-1",
        manifest_sha256="deadbeef",
    )

    assert list_orders(conn, session_id) == []
