"""Read-only research API over the paper-trading ledger (blueprint §02:
"The CLI and API call the same Python domain services"; UI-01).

No chatbot, LLM, or order-routing endpoints here -- this is a thin,
read-only view over `paper.book` / `paper.session` for the research UI
described in the blueprint's app flow. Mutating the ledger (opening a
book, committing a decision, recording a fill) only happens through the
Python domain services directly; a forward-paper-trading loop that drives
them on a schedule is out of scope for v0.1.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from edgecore.db.connection import connect
from edgecore.paper import book as paper_book
from edgecore.paper import session as paper_session
from edgecore.paper.book import PaperLedgerError


class PaperBookOut(BaseModel):
    id: str
    workspace_id: str
    champion_run_id: str
    starting_cash_paise: int
    currency: str
    created_at: str
    status: str
    cash_paise: int
    positions: dict[str, int]


class PaperOrderOut(BaseModel):
    id: str
    instrument_id: str
    side: str
    quantity: int
    status: str
    reason_code: str


class PaperSessionOut(BaseModel):
    id: str
    book_id: str
    decision_session: str
    cutoff_at: str
    decision_committed_at: str | None
    execution_session: str
    state: str
    orders: list[PaperOrderOut]


def _book_out(conn: sqlite3.Connection, b: paper_book.PaperBook) -> PaperBookOut:
    return PaperBookOut(
        id=b.id,
        workspace_id=b.workspace_id,
        champion_run_id=b.champion_run_id,
        starting_cash_paise=b.starting_cash_paise,
        currency=b.currency,
        created_at=b.created_at,
        status=b.status,
        cash_paise=paper_book.cash_paise(conn, b.id),
        positions=paper_book.positions(conn, b.id),
    )


def _session_out(conn: sqlite3.Connection, s: paper_session.PaperSession) -> PaperSessionOut:
    orders = paper_session.list_orders(conn, s.id)
    return PaperSessionOut(
        id=s.id,
        book_id=s.book_id,
        decision_session=s.decision_session,
        cutoff_at=s.cutoff_at,
        decision_committed_at=s.decision_committed_at,
        execution_session=s.execution_session,
        state=s.state,
        orders=[
            PaperOrderOut(
                id=o.id,
                instrument_id=o.instrument_id,
                side=o.side,
                quantity=o.quantity,
                status=o.status,
                reason_code=o.reason_code,
            )
            for o in orders
        ],
    )


def create_app(db_path: Path) -> FastAPI:
    """Build the research API bound to one workspace SQLite file.

    Each request opens and closes its own connection: this is a read-only,
    low-traffic local research tool, not a service under write contention
    (writes go through `paper.book` / `paper.session` directly, serialized
    at the application layer per `db/connection.py`).
    """
    app = FastAPI(
        title="EdgeCore Research API",
        description="Read-only research UI over the paper-trading ledger. No order routing.",
    )

    @app.get("/paper/books", response_model=list[PaperBookOut])
    def list_books_endpoint(workspace_id: str) -> list[PaperBookOut]:
        conn = connect(db_path)
        try:
            books = paper_book.list_books(conn, workspace_id=workspace_id)
            return [_book_out(conn, b) for b in books]
        finally:
            conn.close()

    @app.get("/paper/books/{book_id}", response_model=PaperBookOut)
    def get_book_endpoint(book_id: str) -> PaperBookOut:
        conn = connect(db_path)
        try:
            try:
                b = paper_book.get_book(conn, book_id)
            except PaperLedgerError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return _book_out(conn, b)
        finally:
            conn.close()

    @app.get("/paper/books/{book_id}/sessions", response_model=list[PaperSessionOut])
    def list_sessions_endpoint(book_id: str) -> list[PaperSessionOut]:
        conn = connect(db_path)
        try:
            return [_session_out(conn, s) for s in paper_session.list_sessions(conn, book_id)]
        finally:
            conn.close()

    @app.get("/paper/sessions/{session_id}", response_model=PaperSessionOut)
    def get_session_endpoint(session_id: str) -> PaperSessionOut:
        conn = connect(db_path)
        try:
            try:
                s = paper_session.get_session(conn, session_id)
            except PaperLedgerError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return _session_out(conn, s)
        finally:
            conn.close()

    return app
