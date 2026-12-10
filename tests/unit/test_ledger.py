"""Ledger invariants: append-only, no negative cash/shares, single opening balance."""

from __future__ import annotations

import pytest

from edgecore.simulate.ledger import Ledger, LedgerError


def test_opening_balance_sets_cash() -> None:
    ledger = Ledger()
    ledger.open(1_000_000, occurred_at="2026-01-01T17:30:00Z")
    assert ledger.cash_paise() == 1_000_000
    assert ledger.positions() == {}


def test_cannot_open_twice() -> None:
    ledger = Ledger()
    ledger.open(1_000_000, occurred_at="2026-01-01T17:30:00Z")
    with pytest.raises(LedgerError):
        ledger.open(500_000, occurred_at="2026-01-02T17:30:00Z")


def test_buy_fill_reduces_cash_and_increases_shares() -> None:
    ledger = Ledger()
    ledger.open(1_000_000, occurred_at="2026-01-01T17:30:00Z")
    ledger.apply_fill(
        "EC-SYN-0001", "buy", shares=10, price_paise=10_000, fee_paise=50,
        occurred_at="2026-01-02T03:45:00Z",
    )
    assert ledger.positions() == {"EC-SYN-0001": 10}
    assert ledger.cash_paise() == 1_000_000 - 10 * 10_000 - 50


def test_sell_fill_increases_cash_and_decreases_shares() -> None:
    ledger = Ledger()
    ledger.open(1_000_000, occurred_at="2026-01-01T17:30:00Z")
    ledger.apply_fill(
        "EC-SYN-0001", "buy", shares=10, price_paise=10_000, fee_paise=0,
        occurred_at="2026-01-02T03:45:00Z",
    )
    ledger.apply_fill(
        "EC-SYN-0001", "sell", shares=4, price_paise=11_000, fee_paise=10,
        occurred_at="2026-01-03T03:45:00Z",
    )
    assert ledger.positions() == {"EC-SYN-0001": 6}
    expected_cash = 1_000_000 - 10 * 10_000 + 4 * 11_000 - 10
    assert ledger.cash_paise() == expected_cash


def test_cannot_sell_more_than_held() -> None:
    ledger = Ledger()
    ledger.open(1_000_000, occurred_at="2026-01-01T17:30:00Z")
    with pytest.raises(LedgerError):
        ledger.apply_fill(
            "EC-SYN-0001", "sell", shares=1, price_paise=10_000, fee_paise=0,
            occurred_at="2026-01-02T03:45:00Z",
        )


def test_cannot_buy_past_available_cash() -> None:
    ledger = Ledger()
    ledger.open(100_000, occurred_at="2026-01-01T17:30:00Z")
    with pytest.raises(LedgerError):
        ledger.apply_fill(
            "EC-SYN-0001", "buy", shares=100, price_paise=10_000, fee_paise=0,
            occurred_at="2026-01-02T03:45:00Z",
        )


def test_fill_before_opening_balance_rejected() -> None:
    ledger = Ledger()
    with pytest.raises(LedgerError):
        ledger.apply_fill(
            "EC-SYN-0001", "buy", shares=1, price_paise=10_000, fee_paise=0,
            occurred_at="2026-01-02T03:45:00Z",
        )


def test_entries_are_append_only_sequence() -> None:
    ledger = Ledger()
    ledger.open(1_000_000, occurred_at="2026-01-01T17:30:00Z")
    ledger.apply_fill(
        "EC-SYN-0001", "buy", shares=1, price_paise=10_000, fee_paise=0,
        occurred_at="2026-01-02T03:45:00Z",
    )
    entries = ledger.entries()
    assert [e.sequence for e in entries] == [1, 2]
    assert entries[0].event_type == "opening_balance"
    assert entries[1].event_type == "fill"
