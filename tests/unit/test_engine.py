"""Hand-calculated gate test for the backtest simulator (blueprint §06 Week 2 gate):

"hand-calculated fixture agrees to currency/quantity precision; repeat run
matches within declared tolerances; no fill with missing market data."

Every number asserted below is worked out by hand in this docstring and in
the inline comments, independent of the engine's own arithmetic, using only
the already-unit-tested `fee_paise`/`round_half_up_paise` helpers.

Scenario: one instrument "A", starting cash 1,000,000 paise (INR 10,000.00),
two trading weeks (Mon-Fri, Mon-Fri). The only decision that gets to execute
is the Friday-of-week-1 decision (go to 100% weight in A), filled at the
following Monday's open. The Friday-of-week-2 decision has no further
session to execute into, so it never fires a trade.

raw_close path for A: [100, 101, 102, 103, 104, 106, 107, 108, 109, 110]
raw_open on the execution day (session index 5) is 105.00 (gaps up from the
104.00 decision-time close).

Decision-time (session index 4, close=104.00): target weight 1.0.
  target_shares = floor(1,000,000 / 10,400) = 96

Execution (session index 5, open=105.00, price_paise=10,500):
  cash available = 1,000,000 paise
  max_affordable = 1,000,000 // 10,500 = 95  (less than the 96-share target --
    price drifted up between decision and execution, so the engine must cap
    to what's actually affordable, fee included)
  notional(95) = 95 * 10,500 = 997,500
  fee(buy, 997,500) = exchange_txn(3bps)=299.25 + stamp_duty(1bps)=99.75
                     + slippage(5bps)=498.75 = 897.75 -> round-half-up = 898
  997,500 + 898 = 998,398 <= 1,000,000  -> 95 shares is feasible, no further
    reduction needed.
  cash after fill = 1,000,000 - 997,500 - 898 = 1,602 paise (INR 16.02)

Mark at session index 5 (close=106.00, price_paise=10,600):
  market_value = 95 * 10,600 = 1,007,000 paise
  net_nav = 1,602 + 1,007,000 = 1,008,602 paise (INR 10,086.02)
  gross_nav = net_nav + fees_paid_today(898) = 1,009,500 paise (INR 10,095.00)
  cost_drag = 898 / 1,009,500
  turnover = 997,500 / 1,009,500  (today's traded notional / today's gross NAV)
  drawdown = 0  (net_nav is a new peak; no prior peak exceeded it)
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import polars as pl
import pytest

from edgecore.data.contracts import BARS_SCHEMA
from edgecore.data.time_contract import POST_CLOSE_CUTOFF_TIME
from edgecore.simulate.engine import DecisionContext, run_backtest

STARTING_CASH_PAISE = 1_000_000
RAW_CLOSES = [100.0, 101.0, 102.0, 103.0, 104.0, 106.0, 107.0, 108.0, 109.0, 110.0]
EXECUTION_SESSION_IDX = 5
EXECUTION_OPEN_PRICE = 105.00


def _weekday_sessions(start: date, n: int) -> list[date]:
    days: list[date] = []
    d = start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _build_bars(sessions: list[date]) -> pl.DataFrame:
    rows = []
    for i, session in enumerate(sessions):
        raw_close = RAW_CLOSES[i]
        raw_open = EXECUTION_OPEN_PRICE if i == EXECUTION_SESSION_IDX else raw_close
        rows.append({
            "snapshot_id": "hand-calc-v1",
            "instrument_id": "A",
            "session": session,
            "known_at": datetime.combine(session, POST_CLOSE_CUTOFF_TIME),
            "raw_open": raw_open,
            "raw_high": max(raw_open, raw_close),
            "raw_low": min(raw_open, raw_close),
            "raw_close": raw_close,
            "adjusted_close": raw_close,
            "volume": 1_000_000,
            "flags": [],
        })
    return pl.DataFrame(rows, schema=BARS_SCHEMA)


def _go_all_in_policy(ctx: DecisionContext) -> dict[str, float]:
    return {"A": 1.0}


def _run() -> tuple[pl.DataFrame, list[date]]:
    sessions = _weekday_sessions(date(2026, 1, 5), 10)
    bars = _build_bars(sessions)
    ledger, portfolio_daily = run_backtest(
        run_id="hand-calc-run",
        bars=bars,
        sessions=sessions,
        policy_fn=_go_all_in_policy,
        starting_cash_paise=STARTING_CASH_PAISE,
        universe=["A"],
    )
    return portfolio_daily, sessions


def test_decision_session_has_no_trade_yet() -> None:
    portfolio_daily, sessions = _run()
    row = portfolio_daily.filter(pl.col("session") == sessions[4]).row(0, named=True)
    assert row["cash"] == pytest.approx(10_000.00)
    assert row["net_nav"] == pytest.approx(10_000.00)
    assert row["gross_nav"] == pytest.approx(10_000.00)
    assert row["turnover"] == pytest.approx(0.0)
    assert row["cost_drag"] == pytest.approx(0.0)
    assert row["drawdown"] == pytest.approx(0.0)


def test_execution_session_matches_hand_calculation() -> None:
    portfolio_daily, sessions = _run()
    row = portfolio_daily.filter(pl.col("session") == sessions[EXECUTION_SESSION_IDX]).row(
        0, named=True
    )
    assert row["cash"] == pytest.approx(16.02)
    assert row["net_nav"] == pytest.approx(10_086.02)
    assert row["gross_nav"] == pytest.approx(10_095.00)
    assert row["turnover"] == pytest.approx(997_500 / 1_009_500)
    assert row["cost_drag"] == pytest.approx(898 / 1_009_500)
    assert row["drawdown"] == pytest.approx(0.0)
    assert row["stale_marks"] is False


def test_target_shares_capped_to_affordable_at_execution_price() -> None:
    """Decision-time sizing (96 shares at 104.00) must not survive unchecked
    into execution at a higher price (105.00) -- the engine caps to 95."""
    sessions = _weekday_sessions(date(2026, 1, 5), 10)
    bars = _build_bars(sessions)
    ledger, _ = run_backtest(
        run_id="hand-calc-run",
        bars=bars,
        sessions=sessions,
        policy_fn=_go_all_in_policy,
        starting_cash_paise=STARTING_CASH_PAISE,
        universe=["A"],
    )
    assert ledger.positions() == {"A": 95}
    assert ledger.cash_paise() == 1_602


def test_run_is_deterministic_on_repeat() -> None:
    """Repeat run matches within declared tolerances -- here, exactly."""
    first, _ = _run()
    second, _ = _run()
    assert first.equals(second)
