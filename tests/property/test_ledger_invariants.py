"""Property test (Week 9): the backtest ledger's cash/share
non-negativity invariant (blueprint §02, flagged as a planned property
test since Week 1 -- see tests/property/README.md).

`run_backtest` caps every buy to what's affordable (including the fee
the trade itself would incur) and every sell to current holdings
(`src/edgecore/simulate/engine.py`), so cash should never go negative
and a position should never go short, no matter what a policy asks
for -- including a policy that returns weights outside [0, 1], negative
weights, or asks to trade instruments with missing price data. This
checks that invariant across a wide random space of prices and policy
weights, rather than the one or two hand-picked scenarios in
test_engine.py.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st

from edgecore.data.contracts import BARS_SCHEMA
from edgecore.data.time_contract import POST_CLOSE_CUTOFF_TIME
from edgecore.simulate.engine import DecisionContext, run_backtest

UNIVERSE = ["A", "B"]
N_SESSIONS = 10
STARTING_CASH_PAISE = 1_000_000_00

_price = st.one_of(
    st.none(), st.floats(min_value=1.0, max_value=10_000.0, allow_nan=False, allow_infinity=False)
)
_weight = st.floats(min_value=-2.0, max_value=2.0, allow_nan=False, allow_infinity=False)


def _weekday_sessions(start: date, n: int) -> list[date]:
    days: list[date] = []
    d = start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _build_bars(
    sessions: list[date], prices: dict[str, list[tuple[float | None, float | None]]]
) -> pl.DataFrame:
    rows = []
    for instrument in UNIVERSE:
        for i, session in enumerate(sessions):
            raw_open, raw_close = prices[instrument][i]
            rows.append({
                "snapshot_id": "property-test-v1",
                "instrument_id": instrument,
                "session": session,
                "known_at": datetime.combine(session, POST_CLOSE_CUTOFF_TIME),
                "raw_open": raw_open,
                "raw_high": raw_open if raw_open is not None else raw_close,
                "raw_low": raw_open if raw_open is not None else raw_close,
                "raw_close": raw_close,
                "adjusted_close": raw_close,
                "volume": 1_000_000,
                "flags": [],
            })
    return pl.DataFrame(rows, schema=BARS_SCHEMA)


@settings(max_examples=50, deadline=None)
@given(
    prices_a=st.lists(st.tuples(_price, _price), min_size=N_SESSIONS, max_size=N_SESSIONS),
    prices_b=st.lists(st.tuples(_price, _price), min_size=N_SESSIONS, max_size=N_SESSIONS),
    weight_a=_weight,
    weight_b=_weight,
)
def test_cash_never_negative_and_positions_never_short(
    prices_a: list[tuple[float | None, float | None]],
    prices_b: list[tuple[float | None, float | None]],
    weight_a: float,
    weight_b: float,
) -> None:
    sessions = _weekday_sessions(date(2026, 1, 5), N_SESSIONS)
    bars = _build_bars(sessions, {"A": prices_a, "B": prices_b})

    def policy(ctx: DecisionContext) -> dict[str, float]:
        return {"A": weight_a, "B": weight_b}

    ledger, portfolio_daily = run_backtest(
        run_id="property-run",
        bars=bars,
        sessions=sessions,
        policy_fn=policy,
        starting_cash_paise=STARTING_CASH_PAISE,
        universe=UNIVERSE,
    )

    assert (portfolio_daily["cash"] >= 0).all()
    for shares in ledger.positions().values():
        assert shares >= 0
