"""build_named_policy: dispatch from a CLI-selectable policy name to a
frozen PolicyFn (Week 10)."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import polars as pl
import pytest

from edgecore.data.contracts import BARS_SCHEMA
from edgecore.data.time_contract import POST_CLOSE_CUTOFF_TIME
from edgecore.paper.policy_factory import POLICY_NAMES, build_named_policy
from edgecore.simulate.engine import DecisionContext


def _weekday_sessions(start: date, n: int) -> list[date]:
    days: list[date] = []
    d = start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _bars(sessions: list[date], universe: list[str]) -> pl.DataFrame:
    rows = []
    for instrument in universe:
        for i, session in enumerate(sessions):
            close = 100.0 + i
            rows.append({
                "snapshot_id": "test-v1",
                "instrument_id": instrument,
                "session": session,
                "known_at": datetime.combine(session, POST_CLOSE_CUTOFF_TIME),
                "raw_open": close,
                "raw_high": close,
                "raw_low": close,
                "raw_close": close,
                "adjusted_close": close,
                "volume": 1_000_000,
                "flags": [],
            })
    return pl.DataFrame(rows, schema=BARS_SCHEMA)


@pytest.mark.parametrize("name", POLICY_NAMES)
def test_build_named_policy_returns_callable_policy(name: str) -> None:
    sessions = _weekday_sessions(date(2026, 1, 5), 40)
    universe = ["A", "B"]
    bars = _bars(sessions, universe)

    policy_fn = build_named_policy(
        name, bars=bars, sessions=sessions, universe=universe, top_k=1
    )

    ctx = DecisionContext(
        decision_session=sessions[-1],
        cutoff_at=datetime.combine(sessions[-1], POST_CLOSE_CUTOFF_TIME),
        positions={},
        cash_paise=1_000_000_00,
        nav_paise=1_000_000_00,
        price_lookup={},
        universe=universe,
    )
    weights = policy_fn(ctx)
    assert isinstance(weights, dict)


def test_build_named_policy_rejects_unknown_name() -> None:
    sessions = _weekday_sessions(date(2026, 1, 5), 10)
    bars = _bars(sessions, ["A"])
    with pytest.raises(ValueError, match="unknown policy name"):
        build_named_policy(
            "not_a_real_policy", bars=bars, sessions=sessions, universe=["A"], top_k=1
        )
