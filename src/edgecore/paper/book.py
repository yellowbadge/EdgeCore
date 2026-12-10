"""Persistent paper-trading book (blueprint §03 "Paper", §05 schema).

Forward observation of a frozen "champion" policy, stored in SQLite
(`paper_book` + `ledger_entry`) -- the persisted counterpart to
`simulate.ledger.Ledger`, which only lives for the duration of one
in-memory backtest run. A real champion-policy run is out of scope for
v0.1 (see DECISIONS.md); this module only provides the storage and
projection primitives a paper-trading loop would call.

Everything is integer paise / integer shares, same convention as
`simulate.ledger` and the SQLite schema's "Storage, conventions and
relationships" section.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from ulid import ULID


def new_id() -> str:
    return str(ULID())


class PaperLedgerError(Exception):
    """Raised on an attempted invariant violation (negative cash, unknown book, etc.)."""


@dataclass(frozen=True, slots=True)
class PaperBook:
    id: str
    workspace_id: str
    champion_run_id: str
    starting_cash_paise: int
    currency: str
    created_at: str
    status: str


def create_book(
    conn: sqlite3.Connection,
    *,
    workspace_id: str,
    champion_run_id: str,
    starting_cash_paise: int,
    created_at: str,
    currency: str = "INR",
) -> str:
    """Open a new paper book and write its opening-balance ledger entry.

    Mirrors `simulate.ledger.Ledger.open`: the opening balance is written
    exactly once, as sequence 1, and every later entry is a delta on top of
    it -- cash/positions are always projected from `ledger_entry`, never
    stored as separately-mutable columns.
    """
    if starting_cash_paise < 0:
        raise PaperLedgerError("starting cash must be non-negative")
    book_id = new_id()
    conn.execute("BEGIN")
    try:
        conn.execute(
            """
            INSERT INTO paper_book
                (id, workspace_id, champion_run_id, starting_cash_paise, currency,
                 created_at, status)
            VALUES (?, ?, ?, ?, ?, ?, 'active')
            """,
            (book_id, workspace_id, champion_run_id, starting_cash_paise, currency, created_at),
        )
        conn.execute(
            """
            INSERT INTO ledger_entry
                (id, book_id, session_id, sequence, event_type, instrument_id,
                 shares_delta, cash_delta_paise, source_type, source_id,
                 idempotency_key, occurred_at)
            VALUES (?, ?, NULL, 1, 'opening_balance', NULL, 0, ?, 'paper_book', ?, ?, ?)
            """,
            (new_id(), book_id, starting_cash_paise, book_id, f"{book_id}:open", created_at),
        )
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return book_id


def get_book(conn: sqlite3.Connection, book_id: str) -> PaperBook:
    row = conn.execute("SELECT * FROM paper_book WHERE id = ?", (book_id,)).fetchone()
    if row is None:
        raise PaperLedgerError(f"no paper book with id {book_id!r}")
    return PaperBook(
        id=row["id"],
        workspace_id=row["workspace_id"],
        champion_run_id=row["champion_run_id"],
        starting_cash_paise=row["starting_cash_paise"],
        currency=row["currency"],
        created_at=row["created_at"],
        status=row["status"],
    )


def list_books(conn: sqlite3.Connection, *, workspace_id: str) -> list[PaperBook]:
    rows = conn.execute(
        "SELECT * FROM paper_book WHERE workspace_id = ? ORDER BY created_at", (workspace_id,)
    ).fetchall()
    return [
        PaperBook(
            id=row["id"],
            workspace_id=row["workspace_id"],
            champion_run_id=row["champion_run_id"],
            starting_cash_paise=row["starting_cash_paise"],
            currency=row["currency"],
            created_at=row["created_at"],
            status=row["status"],
        )
        for row in rows
    ]


def cash_paise(conn: sqlite3.Connection, book_id: str) -> int:
    row = conn.execute(
        "SELECT COALESCE(SUM(cash_delta_paise), 0) AS total FROM ledger_entry WHERE book_id = ?",
        (book_id,),
    ).fetchone()
    return int(row["total"])


def positions(conn: sqlite3.Connection, book_id: str) -> dict[str, int]:
    rows = conn.execute(
        """
        SELECT instrument_id, SUM(shares_delta) AS total
        FROM ledger_entry
        WHERE book_id = ? AND instrument_id IS NOT NULL
        GROUP BY instrument_id
        """,
        (book_id,),
    ).fetchall()
    return {row["instrument_id"]: int(row["total"]) for row in rows if row["total"] != 0}
