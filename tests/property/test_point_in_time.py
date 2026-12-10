"""Property test (Week 9): the point-in-time guarantee (blueprint §02
Data and time contract: "A record is usable for a decision cutoff only
if known_at <= cutoff" -- flagged as a planned property test since
Week 1, see tests/property/README.md).

`run_backtest` builds each decision's `DecisionContext.price_lookup` by
filtering on `bar.known_at <= cutoff_at` (`src/edgecore/simulate/engine.py`).
This checks that filter holds across a wide random space of
late-arriving data (bars whose `known_at` lands anywhere from zero to
several sessions after the session itself) rather than one hand-picked
delay pattern -- a policy must never be able to see a bar before it was
actually knowable, no matter how the data happens to be delayed.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st

from edgecore.data.contracts import BARS_SCHEMA
from edgecore.data.time_contract import POST_CLOSE_CUTOFF_TIME
from edgecore.simulate.engine import DecisionContext, run_backtest

N_SESSIONS = 10
STARTING_CASH_PAISE = 1_000_000_00

_delay_days = st.integers(min_value=0, max_value=5)


def _weekday_sessions(start: date, n: int) -> list[date]:
    days: list[date] = []
    d = start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _build_delayed_bars(sessions: list[date], delays: list[int]) -> pl.DataFrame:
    rows = []
    for i, session in enumerate(sessions):
        close = 100.0 + i
        known_at = datetime.combine(session, POST_CLOSE_CUTOFF_TIME) + timedelta(
            days=delays[i]
        )
        rows.append({
            "snapshot_id": "property-test-v1",
            "instrument_id": "A",
            "session": session,
            "known_at": known_at,
            "raw_open": close,
            "raw_high": close,
            "raw_low": close,
            "raw_close": close,
            "adjusted_close": close,
            "volume": 1_000_000,
            "flags": [],
        })
    return pl.DataFrame(rows, schema=BARS_SCHEMA)


@settings(max_examples=50, deadline=None)
@given(delays=st.lists(_delay_days, min_size=N_SESSIONS, max_size=N_SESSIONS))
def test_policy_never_sees_a_bar_known_after_its_cutoff(delays: list[int]) -> None:
    sessions = _weekday_sessions(date(2026, 1, 5), N_SESSIONS)
    bars = _build_delayed_bars(sessions, delays)
    observed: list[tuple[datetime, dict[object, object]]] = []

    def spy_policy(ctx: DecisionContext) -> dict[str, float]:
        observed.append((ctx.cutoff_at, dict(ctx.price_lookup)))
        return {}

    run_backtest(
        run_id="pit-run",
        bars=bars,
        sessions=sessions,
        policy_fn=spy_policy,
        starting_cash_paise=STARTING_CASH_PAISE,
        universe=["A"],
    )

    assert observed, "expected at least one weekly decision session to fire"
    for cutoff_at, price_lookup in observed:
        for bar in price_lookup.values():
            assert bar.known_at <= cutoff_at
