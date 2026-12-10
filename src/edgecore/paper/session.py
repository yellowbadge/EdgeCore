"""Paper-session state machine (blueprint §03 "Paper", §05 schema).

A `paper_session` observes one decision cutoff of a frozen champion policy:
`draft` (opened, before cutoff) -> `decision_committed` (orders proposed at
cutoff) -> `awaiting_execution_data` (waiting on next-session fills) ->
terminal `reconciled` | `blocked`. A session may also terminate as
`skipped`, used only when a human or operator explicitly cancels a session
before it is committed (e.g. a data-quality halt) -- never as an automatic
consequence of the policy proposing zero orders, which is itself a valid,
fully committable decision.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from edgecore.paper.book import PaperLedgerError, new_id

_VALID_TRANSITIONS: dict[str, set[str]] = {
    "draft": {"decision_committed", "skipped"},
    "decision_committed": {"awaiting_execution_data"},
    "awaiting_execution_data": {"reconciled", "blocked"},
    "reconciled": set(),
    "blocked": set(),
    "skipped": set(),
}


@dataclass(frozen=True, slots=True)
class OrderIntent:
    instrument_id: str
    side: str  # buy | sell
    quantity: int


@dataclass(frozen=True, slots=True)
class PaperOrder:
    id: str
    instrument_id: str
    side: str
    quantity: int
    status: str
    reason_code: str


@dataclass(frozen=True, slots=True)
class PaperSession:
    id: str
    book_id: str
    decision_session: str
    cutoff_at: str
    decision_committed_at: str | None
    execution_session: str
    decision_snapshot_id: str
    settlement_snapshot_id: str | None
    state: str
    manifest_sha256: str


def _get_state(conn: sqlite3.Connection, session_id: str) -> str:
    row = conn.execute(
        "SELECT state FROM paper_session WHERE id = ?", (session_id,)
    ).fetchone()
    if row is None:
        raise PaperLedgerError(f"no paper session with id {session_id!r}")
    return str(row["state"])


def _transition(conn: sqlite3.Connection, session_id: str, *, to: str) -> None:
    current = _get_state(conn, session_id)
    if to not in _VALID_TRANSITIONS.get(current, set()):
        raise PaperLedgerError(f"invalid paper_session transition {current!r} -> {to!r}")
    conn.execute("UPDATE paper_session SET state = ? WHERE id = ?", (to, session_id))


def open_session(
    conn: sqlite3.Connection,
    *,
    book_id: str,
    decision_session: str,
    cutoff_at: str,
    execution_session: str,
    decision_snapshot_id: str,
    manifest_sha256: str,
) -> str:
    """Open a `draft` session for one decision cutoff. Blueprint: unique per
    `(book_id, decision_session)` -- re-opening the same decision session for
    a book is a data error, not a new attempt, and is rejected by the
    schema's UNIQUE constraint."""
    session_id = new_id()
    conn.execute(
        """
        INSERT INTO paper_session
            (id, book_id, decision_session, cutoff_at, decision_committed_at,
             execution_session, decision_snapshot_id, settlement_snapshot_id,
             state, manifest_sha256)
        VALUES (?, ?, ?, ?, NULL, ?, ?, NULL, 'draft', ?)
        """,
        (
            session_id,
            book_id,
            decision_session,
            cutoff_at,
            execution_session,
            decision_snapshot_id,
            manifest_sha256,
        ),
    )
    return session_id


def commit_decision(
    conn: sqlite3.Connection,
    session_id: str,
    orders: list[OrderIntent],
    *,
    committed_at: str,
) -> list[str]:
    """Lock in the policy's decision at cutoff: `draft` -> `decision_committed`.

    An empty `orders` list is a legitimate committed decision (the policy
    chose not to trade this session) and is NOT the same as `skipped`, which
    is reserved for a session that never reached a committed decision at all.
    Returns the new `paper_order` ids, each `proposed`.
    """
    conn.execute("BEGIN")
    try:
        _transition(conn, session_id, to="decision_committed")
        conn.execute(
            "UPDATE paper_session SET decision_committed_at = ? WHERE id = ?",
            (committed_at, session_id),
        )
        order_ids: list[str] = []
        for order in orders:
            order_id = new_id()
            conn.execute(
                """
                INSERT INTO paper_order
                    (id, paper_session_id, instrument_id, side, quantity, status, reason_code)
                VALUES (?, ?, ?, ?, ?, 'proposed', 'policy_decision')
                """,
                (order_id, session_id, order.instrument_id, order.side, order.quantity),
            )
            order_ids.append(order_id)
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return order_ids


def start_awaiting_execution(conn: sqlite3.Connection, session_id: str) -> None:
    """`decision_committed` -> `awaiting_execution_data`, once orders have
    been proposed and the system is now waiting on next-session fills."""
    _transition(conn, session_id, to="awaiting_execution_data")


def resolve_order(
    conn: sqlite3.Connection, order_id: str, *, status: str, reason_code: str
) -> None:
    """Explicitly resolve a `proposed` order with no fill -- `unfilled` (no
    reliable execution data, or nothing affordable) or `blocked` (something
    about the order itself is invalid). This is what keeps an order out of
    `reconcile_session`'s "unresolved `proposed` order" gap check without a
    fill ever being recorded against it."""
    if status not in ("unfilled", "blocked"):
        raise PaperLedgerError(
            f"resolve_order status must be 'unfilled' or 'blocked', got {status!r}"
        )
    conn.execute(
        "UPDATE paper_order SET status = ?, reason_code = ? WHERE id = ?",
        (status, reason_code, order_id),
    )


def record_fill(
    conn: sqlite3.Connection,
    *,
    book_id: str,
    session_id: str,
    order_id: str,
    instrument_id: str,
    side: str,
    execution_ref: str,
    quantity: int,
    price_paise: int,
    fee_paise: int,
    filled_at: str,
) -> None:
    """Record one fill against a proposed order: writes `paper_fill`, the
    matching append-only `ledger_entry`, and marks the order `filled`.

    This does not itself decide the session's terminal state -- that is
    `reconcile_session`'s job, once all of a session's orders have either a
    fill or an explicit `unfilled`/`blocked` resolution.
    """
    if quantity <= 0:
        raise PaperLedgerError(f"fill quantity must be positive, got {quantity}")
    if price_paise <= 0:
        raise PaperLedgerError(f"fill price must be positive, got {price_paise}")
    if fee_paise < 0:
        raise PaperLedgerError(f"fee must be non-negative, got {fee_paise}")
    if side not in ("buy", "sell"):
        raise PaperLedgerError(f"side must be 'buy' or 'sell', got {side!r}")

    sign = 1 if side == "buy" else -1
    cash_delta = -sign * quantity * price_paise - fee_paise
    shares_delta = sign * quantity

    conn.execute("BEGIN")
    try:
        conn.execute(
            """
            INSERT INTO paper_fill
                (id, order_id, execution_ref, filled_at, quantity, price_paise, fee_paise)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (new_id(), order_id, execution_ref, filled_at, quantity, price_paise, fee_paise),
        )
        conn.execute("UPDATE paper_order SET status = 'filled' WHERE id = ?", (order_id,))
        next_seq = conn.execute(
            "SELECT COALESCE(MAX(sequence), 0) + 1 AS n FROM ledger_entry WHERE book_id = ?",
            (book_id,),
        ).fetchone()["n"]
        conn.execute(
            """
            INSERT INTO ledger_entry
                (id, book_id, session_id, sequence, event_type, instrument_id,
                 shares_delta, cash_delta_paise, source_type, source_id,
                 idempotency_key, occurred_at)
            VALUES (?, ?, ?, ?, 'fill', ?, ?, ?, 'paper_order', ?, ?, ?)
            """,
            (
                new_id(),
                book_id,
                session_id,
                next_seq,
                instrument_id,
                shares_delta,
                cash_delta,
                order_id,
                f"{order_id}:{execution_ref}",
                filled_at,
            ),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def get_session(conn: sqlite3.Connection, session_id: str) -> PaperSession:
    row = conn.execute(
        "SELECT * FROM paper_session WHERE id = ?", (session_id,)
    ).fetchone()
    if row is None:
        raise PaperLedgerError(f"no paper session with id {session_id!r}")
    return PaperSession(
        id=row["id"],
        book_id=row["book_id"],
        decision_session=row["decision_session"],
        cutoff_at=row["cutoff_at"],
        decision_committed_at=row["decision_committed_at"],
        execution_session=row["execution_session"],
        decision_snapshot_id=row["decision_snapshot_id"],
        settlement_snapshot_id=row["settlement_snapshot_id"],
        state=row["state"],
        manifest_sha256=row["manifest_sha256"],
    )


def list_sessions(conn: sqlite3.Connection, book_id: str) -> list[PaperSession]:
    rows = conn.execute(
        "SELECT * FROM paper_session WHERE book_id = ? ORDER BY decision_session",
        (book_id,),
    ).fetchall()
    return [
        PaperSession(
            id=row["id"],
            book_id=row["book_id"],
            decision_session=row["decision_session"],
            cutoff_at=row["cutoff_at"],
            decision_committed_at=row["decision_committed_at"],
            execution_session=row["execution_session"],
            decision_snapshot_id=row["decision_snapshot_id"],
            settlement_snapshot_id=row["settlement_snapshot_id"],
            state=row["state"],
            manifest_sha256=row["manifest_sha256"],
        )
        for row in rows
    ]


def list_orders(conn: sqlite3.Connection, session_id: str) -> list[PaperOrder]:
    rows = conn.execute(
        "SELECT * FROM paper_order WHERE paper_session_id = ? ORDER BY id",
        (session_id,),
    ).fetchall()
    return [
        PaperOrder(
            id=row["id"],
            instrument_id=row["instrument_id"],
            side=row["side"],
            quantity=row["quantity"],
            status=row["status"],
            reason_code=row["reason_code"],
        )
        for row in rows
    ]


def reconcile_session(
    conn: sqlite3.Connection,
    session_id: str,
    *,
    settlement_snapshot_id: str,
    occurred_at: str,
) -> str:
    """Decide and apply this session's terminal state once execution data
    for `execution_session` has arrived.

    Any order still `proposed` -- no fill recorded, and not explicitly
    resolved to `unfilled`/`blocked` by upstream code -- means settlement
    data arrived but this order was never accounted for. That is a gap, not
    a decision, so it blocks the whole session rather than reconciling with
    a silent hole in the ledger. A session with zero orders (abstention)
    has nothing unresolved and reconciles trivially.
    """
    orders = list_orders(conn, session_id)
    has_unresolved_order = any(order.status == "proposed" for order in orders)
    to = "blocked" if has_unresolved_order else "reconciled"

    conn.execute("BEGIN")
    try:
        _transition(conn, session_id, to=to)
        conn.execute(
            "UPDATE paper_session SET settlement_snapshot_id = ? WHERE id = ?",
            (settlement_snapshot_id, session_id),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return to
