"""Champion-policy run loop: drives the paper ledger forward one decision
cycle at a time, reusing the backtest engine's exact decision and
execution semantics (`simulate.engine`'s `DecisionContext`, the same
weight -> target-shares sizing, the same cash-affordability capping) so a
paper book's performance is comparable to the backtest that selected this
policy as champion in the first place.

Two phases, matching the `paper_session` state machine (blueprint §03
"Paper"):

  - `propose_decision`: at a weekly decision cutoff, call the frozen
    policy with data known as of that cutoff, size target shares, diff
    against current holdings, and commit the resulting orders.
  - `settle_decision`: once execution-session data (next-session opens)
    arrives, resolve every proposed order -- fill, or explicitly mark
    `unfilled`/`blocked` -- then reconcile the session.

Running a champion policy on a schedule (a cron job, say) is out of scope
here; this module only provides the two functions such a scheduler would
call once per decision cycle.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import date, datetime

from edgecore.paper import book as paper_book
from edgecore.paper.session import (
    OrderIntent,
    PaperOrder,
    commit_decision,
    list_orders,
    open_session,
    reconcile_session,
    record_fill,
    resolve_order,
    start_awaiting_execution,
)
from edgecore.simulate.costs import CostProfile, fee_paise, find_profile, round_half_up_paise
from edgecore.simulate.engine import BarRow, DecisionContext, PolicyFn


def propose_decision(
    conn: sqlite3.Connection,
    *,
    book_id: str,
    policy_fn: PolicyFn,
    price_lookup: dict[tuple[str, date], BarRow],
    universe: list[str],
    decision_session: date,
    cutoff_at: datetime,
    execution_session: date,
    decision_snapshot_id: str,
    manifest_sha256: str,
) -> str:
    """Call the frozen champion policy at one decision cutoff and commit
    the resulting orders to a new paper session.

    Mirrors `simulate.engine.run_backtest`'s decision step exactly: NAV is
    marked from known close prices, the policy only ever sees a
    `price_lookup` already restricted to `known_at <= cutoff_at`, and
    target shares are sized the same way (`int((weight * nav) //
    price)`). The only difference is where the inputs come from -- the
    live paper ledger instead of an in-memory backtest ledger.
    """
    current_positions = paper_book.positions(conn, book_id)
    cash_paise = paper_book.cash_paise(conn, book_id)

    known_price_lookup = {
        key: bar for key, bar in price_lookup.items() if bar.known_at <= cutoff_at
    }
    market_value_paise = 0
    for instrument, shares in current_positions.items():
        bar = known_price_lookup.get((instrument, decision_session))
        price = bar.raw_close if bar is not None and bar.raw_close is not None else 0.0
        market_value_paise += shares * round_half_up_paise(price * 100)
    nav_paise = cash_paise + market_value_paise

    ctx = DecisionContext(
        decision_session=decision_session,
        cutoff_at=cutoff_at,
        positions=current_positions,
        cash_paise=cash_paise,
        nav_paise=nav_paise,
        price_lookup=known_price_lookup,
        universe=universe,
    )
    target_weights = policy_fn(ctx)

    target_shares: dict[str, int] = dict.fromkeys(current_positions, 0)
    for instrument, weight in target_weights.items():
        bar = known_price_lookup.get((instrument, decision_session))
        if bar is None or bar.raw_close is None:
            continue  # can't size without a known price; treat as HOLD
        price_paise = round_half_up_paise(bar.raw_close * 100)
        target_shares[instrument] = int((weight * nav_paise) // price_paise)

    orders = [
        OrderIntent(
            instrument_id=instrument,
            side="buy" if delta > 0 else "sell",
            quantity=abs(delta),
        )
        for instrument, target in target_shares.items()
        if (delta := target - current_positions.get(instrument, 0)) != 0
    ]

    session_id = open_session(
        conn,
        book_id=book_id,
        decision_session=str(decision_session),
        cutoff_at=cutoff_at.isoformat(),
        execution_session=str(execution_session),
        decision_snapshot_id=decision_snapshot_id,
        manifest_sha256=manifest_sha256,
    )
    commit_decision(conn, session_id, orders, committed_at=cutoff_at.isoformat())
    start_awaiting_execution(conn, session_id)
    return session_id


@dataclass(frozen=True, slots=True)
class OrderOutcome:
    """What `settle_decision` should do with one proposed order.

    `fill_quantity` of 0 means no fill is recorded at all -- `status` and
    `reason_code` are only consulted in that case, to explicitly resolve
    the order via `resolve_order` (`unfilled` or `blocked`)."""

    fill_quantity: int
    status: str = "unfilled"
    reason_code: str = "unresolved"


def _resolve_order_outcome(
    order: PaperOrder,
    *,
    price_paise: int | None,
    requested_quantity: int,
    capped_quantity: int,
) -> OrderOutcome:
    """Decide how one proposed order resolves at settlement time.

    `price_paise` is None if `execution_session` has no reliable open print
    for this instrument (blueprint: "If an open is missing ... block
    modeled execution for that name"); otherwise `capped_quantity` is the
    quantity that's actually affordable (buy, after the same cash +
    fee-inclusive capping `run_backtest` does) or available (sell, capped
    to current holdings) -- `0 <= capped_quantity <= requested_quantity`.

    Mirrors `run_backtest`'s behaviour exactly rather than treating a
    shortfall as something to flag: whatever quantity is affordable or
    available gets filled, partial or not, so a paper book's performance
    stays directly comparable to the backtest that selected this policy
    as champion -- the whole point of paper trading here is to observe
    the same frozen policy under the same execution rules, not a stricter
    one.
    """
    if price_paise is None:
        return OrderOutcome(fill_quantity=0, status="unfilled", reason_code="missing_open")
    if capped_quantity > 0:
        return OrderOutcome(fill_quantity=capped_quantity)
    reason_code = "cash_capped" if order.side == "buy" else "insufficient_shares"
    return OrderOutcome(fill_quantity=0, status="unfilled", reason_code=reason_code)


def settle_decision(
    conn: sqlite3.Connection,
    *,
    book_id: str,
    session_id: str,
    execution_session: date,
    price_lookup: dict[tuple[str, date], BarRow],
    settlement_snapshot_id: str,
    cost_profile: CostProfile | None = None,
    stressed_costs: bool = False,
    occurred_at: str,
) -> str:
    """Resolve every proposed order in `session_id` against
    `execution_session`'s open prices, then reconcile the session.

    Every order is resolved one way or another before `reconcile_session`
    runs -- there is never a `proposed` order left over from this
    function, by construction.
    """
    profile = cost_profile or find_profile(execution_session)

    for order in list_orders(conn, session_id):
        bar = price_lookup.get((order.instrument_id, execution_session))
        price_paise = (
            round_half_up_paise(bar.raw_open * 100)
            if bar is not None and bar.raw_open is not None
            else None
        )

        if price_paise is None:
            capped_quantity = 0
        elif order.side == "sell":
            available_shares = paper_book.positions(conn, book_id).get(order.instrument_id, 0)
            capped_quantity = min(order.quantity, available_shares)
        else:
            available_cash_paise = paper_book.cash_paise(conn, book_id)
            shares = min(order.quantity, available_cash_paise // price_paise)
            while shares > 0:
                notional = shares * price_paise
                fee = fee_paise(profile, "buy", notional, stressed=stressed_costs)
                if notional + fee <= available_cash_paise:
                    break
                shares -= 1
            capped_quantity = shares

        outcome = _resolve_order_outcome(
            order,
            price_paise=price_paise,
            requested_quantity=order.quantity,
            capped_quantity=capped_quantity,
        )

        if outcome.fill_quantity > 0:
            assert price_paise is not None
            notional = outcome.fill_quantity * price_paise
            fee = fee_paise(profile, order.side, notional, stressed=stressed_costs)
            record_fill(
                conn,
                book_id=book_id,
                session_id=session_id,
                order_id=order.id,
                instrument_id=order.instrument_id,
                side=order.side,
                execution_ref=f"{session_id}:{order.id}",
                quantity=outcome.fill_quantity,
                price_paise=price_paise,
                fee_paise=fee,
                filled_at=occurred_at,
            )
        else:
            resolve_order(conn, order.id, status=outcome.status, reason_code=outcome.reason_code)

    return reconcile_session(
        conn, session_id, settlement_snapshot_id=settlement_snapshot_id, occurred_at=occurred_at
    )
