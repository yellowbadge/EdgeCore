"""Backtest simulator: weekly decisions, next-session-open fills, daily marks.

Blueprint §02 Simulator / §02 Data and time contract:
  - "Rebalance on the last trading session of the week."
  - "Simulation evaluates eligible orders from next exchange-session open;
    next-session data are unavailable to the decision service."
  - "If an open is missing ... block modeled execution for that name; leave
    stale marks visible."
  - "Assume next-open execution only where tradability rules allow; daily
    bars do not establish queue position or guaranteed fills."

This module is deliberately pure-Python-over-dicts for the hot loop (not
expressions over a Polars LazyFrame) so the hand-calculated fixture test can
trace every number by hand against the same arithmetic the engine runs.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime

import polars as pl

from edgecore.data.contracts import PORTFOLIO_DAILY_SCHEMA
from edgecore.data.time_contract import MARKET_OPEN_TIME_UTC, POST_CLOSE_CUTOFF_TIME
from edgecore.simulate.costs import CostProfile, fee_paise, find_profile, round_half_up_paise
from edgecore.simulate.ledger import Ledger


@dataclass(frozen=True, slots=True)
class BarRow:
    raw_open: float | None
    raw_close: float | None
    known_at: datetime


def build_price_lookup(bars: pl.DataFrame) -> dict[tuple[str, date], BarRow]:
    lookup: dict[tuple[str, date], BarRow] = {}
    for row in bars.iter_rows(named=True):
        lookup[(row["instrument_id"], row["session"])] = BarRow(
            raw_open=row["raw_open"], raw_close=row["raw_close"], known_at=row["known_at"]
        )
    return lookup


def weekly_decision_sessions(sessions: list[date]) -> set[date]:
    """The last trading session of each ISO week, from a sorted session list."""
    last_of_week: dict[tuple[int, int], date] = {}
    for session in sessions:
        iso_year, iso_week, _ = session.isocalendar()
        key = (iso_year, iso_week)
        if key not in last_of_week or session > last_of_week[key]:
            last_of_week[key] = session
    return set(last_of_week.values())


@dataclass(frozen=True, slots=True)
class DecisionContext:
    """Everything a policy function is allowed to see at a decision cutoff.

    `price_lookup` here is already restricted to rows known at `cutoff_at` --
    a policy that only reads from this context cannot see future data by
    construction, independent of whatever the policy itself does right.
    """

    decision_session: date
    cutoff_at: datetime
    positions: dict[str, int]
    cash_paise: int
    nav_paise: int
    price_lookup: dict[tuple[str, date], BarRow]
    universe: list[str]


PolicyFn = Callable[[DecisionContext], dict[str, float]]
"""A policy maps a DecisionContext to target portfolio weights (fraction of
NAV, instrument_id -> weight in [0, 1]). An instrument present in current
holdings but absent from the returned map is treated as target weight 0."""


def run_backtest(
    run_id: str,
    bars: pl.DataFrame,
    sessions: list[date],
    policy_fn: PolicyFn,
    starting_cash_paise: int,
    universe: list[str],
    cost_profile: CostProfile | None = None,
    stressed_costs: bool = False,
) -> tuple[Ledger, pl.DataFrame]:
    """Run one backtest over `sessions` (already chronological, no gaps assumed)."""
    price_lookup = build_price_lookup(bars)
    decision_sessions = weekly_decision_sessions(sessions)

    ledger = Ledger()
    opening_dt = datetime.combine(sessions[0], POST_CLOSE_CUTOFF_TIME)
    ledger.open(starting_cash_paise, occurred_at=opening_dt.isoformat())

    pending_targets: dict[str, int] = {}
    last_known_price: dict[str, float] = {}
    peak_net_nav_paise = starting_cash_paise
    rows: list[dict[str, object]] = []

    for idx, session in enumerate(sessions):
        fees_paid_today_paise = 0
        traded_notional_today_paise = 0
        stale = False

        # 1. Execute pending targets (set at the previous decision session) at
        # this session's open.
        if pending_targets:
            profile = cost_profile or find_profile(session)
            for instrument, target_shares in list(pending_targets.items()):
                current_shares = ledger.positions().get(instrument, 0)
                delta = target_shares - current_shares
                if delta == 0:
                    continue
                bar = price_lookup.get((instrument, session))
                if bar is None or bar.raw_open is None:
                    continue  # blocked: no reliable open print; leave unfilled
                price_paise = round_half_up_paise(bar.raw_open * 100)
                side = "buy" if delta > 0 else "sell"
                shares = abs(delta)
                if side == "sell":
                    shares = min(shares, current_shares)
                else:
                    # Price may have drifted between the decision cutoff and
                    # this execution-session open, so the decision-time
                    # target can overshoot what's actually affordable now.
                    # Cap to cash on hand, including the fee this trade
                    # itself would incur.
                    cash_available = ledger.cash_paise()
                    max_affordable = cash_available // price_paise if price_paise > 0 else 0
                    shares = min(shares, max_affordable)
                    while shares > 0:
                        notional = shares * price_paise
                        fee = fee_paise(profile, side, notional, stressed=stressed_costs)
                        if notional + fee <= cash_available:
                            break
                        shares -= 1
                if shares == 0:
                    continue
                notional = shares * price_paise
                fee = fee_paise(profile, side, notional, stressed=stressed_costs)
                ledger.apply_fill(
                    instrument, side, shares, price_paise, fee,
                    occurred_at=datetime.combine(session, MARKET_OPEN_TIME_UTC).isoformat(),
                )
                fees_paid_today_paise += fee
                traded_notional_today_paise += notional
            pending_targets = {}

        # 2. Mark NAV for this session.
        market_value_paise = 0
        for instrument, shares in ledger.positions().items():
            bar = price_lookup.get((instrument, session))
            if bar is not None and bar.raw_close is not None:
                price = bar.raw_close
                last_known_price[instrument] = price
            else:
                stale = True
                price = last_known_price.get(instrument, 0.0)
            market_value_paise += shares * round_half_up_paise(price * 100)

        net_nav_paise = ledger.cash_paise() + market_value_paise
        gross_nav_paise = net_nav_paise + fees_paid_today_paise
        peak_net_nav_paise = max(peak_net_nav_paise, net_nav_paise)
        drawdown = (
            (peak_net_nav_paise - net_nav_paise) / peak_net_nav_paise
            if peak_net_nav_paise > 0 else 0.0
        )
        cost_drag = fees_paid_today_paise / gross_nav_paise if gross_nav_paise > 0 else 0.0
        turnover = (
            traded_notional_today_paise / gross_nav_paise if gross_nav_paise > 0 else 0.0
        )

        rows.append({
            "run_id": run_id,
            "session": session,
            "gross_nav": gross_nav_paise / 100.0,
            "net_nav": net_nav_paise / 100.0,
            "cash": ledger.cash_paise() / 100.0,
            "turnover": turnover,
            "cost_drag": cost_drag,
            "drawdown": drawdown,
            "stale_marks": stale,
        })

        # 3. On a weekly decision session (with a future session to execute
        # into), compute new targets using only data known at this cutoff.
        if session in decision_sessions and idx + 1 < len(sessions):
            cutoff_at = datetime.combine(session, POST_CLOSE_CUTOFF_TIME)
            known_price_lookup = {
                key: bar for key, bar in price_lookup.items() if bar.known_at <= cutoff_at
            }
            ctx = DecisionContext(
                decision_session=session,
                cutoff_at=cutoff_at,
                positions=ledger.positions(),
                cash_paise=ledger.cash_paise(),
                nav_paise=net_nav_paise,
                price_lookup=known_price_lookup,
                universe=universe,
            )
            target_weights = policy_fn(ctx)

            new_targets: dict[str, int] = defaultdict(int)
            for instrument in ledger.positions():
                new_targets[instrument] = 0  # absence from target_weights means "exit"
            for instrument, weight in target_weights.items():
                bar = known_price_lookup.get((instrument, session))
                if bar is None or bar.raw_close is None:
                    continue  # can't size without a known price; treat as HOLD
                price_paise = round_half_up_paise(bar.raw_close * 100)
                new_targets[instrument] = int((weight * net_nav_paise) // price_paise)
            pending_targets = dict(new_targets)

    portfolio_daily = pl.DataFrame(rows, schema=PORTFOLIO_DAILY_SCHEMA)
    return ledger, portfolio_daily
