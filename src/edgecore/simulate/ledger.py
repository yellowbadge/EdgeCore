"""In-process cash/holdings ledger for a single backtest run.

Blueprint §05: "Append-only; adjustments use compensating entries. Opening
balances written once." This mirrors the SQLite `ledger_entry` table's
semantics (same event types, same append-only discipline) but lives
entirely in memory for a backtest `run`, where there is no SQLite paper_book
-- that table is reserved for the separate forward-paper-observation flow
(blueprint §03 Paper, built in Week 5). A backtest's ledger can still be
persisted into `ledger_entry` later by replaying `.entries()` verbatim.

Everything is integer paise / integer shares, per §05 "Storage, conventions
and relationships": "Store INR cash as integer paise and paper quantities as
integer shares." Floats only appear at the boundary when producing
research-facing Parquet rows (contracts.PORTFOLIO_DAILY_SCHEMA).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    sequence: int
    event_type: str  # opening_balance | fill | fee | corporate_action | compensating_adjustment
    instrument_id: str | None
    shares_delta: int
    cash_delta_paise: int
    occurred_at: str  # ISO-8601, UTC


class LedgerError(Exception):
    """Raised on an attempted invariant violation (negative cash/shares, double opening, etc.)."""


class Ledger:
    """Append-only cash/holdings ledger. Positions and cash are always
    projected from `entries()`, never stored as separately-mutable state, so
    the two can never drift apart."""

    def __init__(self) -> None:
        self._entries: list[LedgerEntry] = []
        self._opened = False

    def open(self, starting_cash_paise: int, *, occurred_at: str) -> None:
        if self._opened:
            raise LedgerError("opening balance already written for this ledger")
        if starting_cash_paise < 0:
            raise LedgerError("starting cash must be non-negative")
        self._append(
            event_type="opening_balance",
            instrument_id=None,
            shares_delta=0,
            cash_delta_paise=starting_cash_paise,
            occurred_at=occurred_at,
        )
        self._opened = True

    def apply_fill(
        self,
        instrument_id: str,
        side: str,
        shares: int,
        price_paise: int,
        fee_paise: int,
        *,
        occurred_at: str,
    ) -> None:
        if not self._opened:
            raise LedgerError("ledger has no opening balance yet")
        if shares <= 0:
            raise LedgerError(f"fill shares must be positive, got {shares}")
        if price_paise <= 0:
            raise LedgerError(f"fill price must be positive, got {price_paise}")
        if fee_paise < 0:
            raise LedgerError(f"fee must be non-negative, got {fee_paise}")
        if side not in ("buy", "sell"):
            raise LedgerError(f"side must be 'buy' or 'sell', got {side!r}")

        sign = 1 if side == "buy" else -1
        notional = shares * price_paise
        cash_delta = -sign * notional - fee_paise
        shares_delta = sign * shares

        projected_cash = self.cash_paise() + cash_delta
        if projected_cash < 0:
            raise LedgerError(
                f"fill would take cash negative ({projected_cash} paise) for {instrument_id}"
            )
        if side == "sell" and self.positions().get(instrument_id, 0) < shares:
            raise LedgerError(
                f"fill would take {instrument_id} shares negative (long-only ledger)"
            )

        self._append(
            event_type="fill",
            instrument_id=instrument_id,
            shares_delta=shares_delta,
            cash_delta_paise=cash_delta,
            occurred_at=occurred_at,
        )

    def positions(self) -> dict[str, int]:
        positions: dict[str, int] = {}
        for entry in self._entries:
            if entry.instrument_id is None or entry.shares_delta == 0:
                continue
            prior = positions.get(entry.instrument_id, 0)
            positions[entry.instrument_id] = prior + entry.shares_delta
        return {k: v for k, v in positions.items() if v != 0}

    def cash_paise(self) -> int:
        return sum(e.cash_delta_paise for e in self._entries)

    def entries(self) -> list[LedgerEntry]:
        return list(self._entries)

    def _append(
        self,
        *,
        event_type: str,
        instrument_id: str | None,
        shares_delta: int,
        cash_delta_paise: int,
        occurred_at: str,
    ) -> None:
        self._entries.append(
            LedgerEntry(
                sequence=len(self._entries) + 1,
                event_type=event_type,
                instrument_id=instrument_id,
                shares_delta=shares_delta,
                cash_delta_paise=cash_delta_paise,
                occurred_at=occurred_at,
            )
        )
