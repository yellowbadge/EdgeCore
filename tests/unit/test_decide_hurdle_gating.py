"""Behavioral test of the core EC-04 thesis: build_decision_policy must
actually refuse small-gain trades once past warm-up, while still acting on
large-gain ones -- that's the entire point of the hurdle, and it's the one
property a plumbing-only test wouldn't catch."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import polars as pl

from edgecore.data.contracts import FORECASTS_SCHEMA
from edgecore.data.time_contract import POST_CLOSE_CUTOFF_TIME
from edgecore.policy.decide import build_decision_policy
from edgecore.simulate.engine import BarRow, DecisionContext


def _weekdays(start: date, n: int) -> list[date]:
    days: list[date] = []
    d = start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _warm_up_forecasts(run_id: str, instrument_id: str, sessions: list[date]) -> pl.DataFrame:
    """20+ matured, consistently-wrong-by-a-known-amount forecasts so the
    tracker exits warm-up with a known trailing error, deterministically."""
    rows = [
        {
            "run_id": run_id, "instrument_id": instrument_id, "decision_session": session,
            "horizon_sessions": 5, "q10": 0.0, "q50": 0.05, "q90": 0.06,
            "sector_baseline": 0.05, "model_version": "lgbm-quantile-v1",
        }
        for session in sessions
    ]
    return pl.DataFrame(rows, schema=FORECASTS_SCHEMA)


def _ctx(decision_session: date, price: float) -> DecisionContext:
    return DecisionContext(
        decision_session=decision_session,
        cutoff_at=datetime.combine(decision_session, POST_CLOSE_CUTOFF_TIME),
        positions={},
        cash_paise=0,
        nav_paise=10_000_000_000,  # large NAV so cost_fraction is negligible
        price_lookup={
            ("A", decision_session): BarRow(
                raw_open=price, raw_close=price,
                known_at=datetime.combine(decision_session, POST_CLOSE_CUTOFF_TIME),
            )
        },
        universe=["A"],
    )


def test_small_gain_is_held_once_past_warmup() -> None:
    all_sessions = _weekdays(date(2026, 1, 5), 60)
    warmup_sessions = all_sessions[:30]
    # Residual for each warm-up forecast: q50(0.05) - realized(0.05) = 0 --
    # trailing error settles at 0, so the hurdle sits at the fixed floor.
    labels = {("A", s): 0.05 for s in warmup_sessions}
    forecasts = _warm_up_forecasts("gate-check", "A", warmup_sessions)

    decision_session = all_sessions[35]
    # q50 just barely positive, wide spread -> utility just barely above
    # zero, well under the fixed floor hurdle (0.0025) once cost is added.
    tiny_forecast = pl.concat([
        forecasts,
        pl.DataFrame(
            [{
                "run_id": "gate-check", "instrument_id": "A", "decision_session": decision_session,
                "horizon_sessions": 5, "q10": -0.05, "q50": 0.001, "q90": 0.002,
                "sector_baseline": 0.001, "model_version": "lgbm-quantile-v1",
            }],
            schema=FORECASTS_SCHEMA,
        ),
    ])
    policy = build_decision_policy(tiny_forecast, labels, all_sessions)

    weights = policy(_ctx(decision_session, price=100.0))
    assert weights.get("A", 0.0) == 0.0  # held at prior (no position) -- HOLD, not ACT


def test_large_gain_clears_the_hurdle_once_past_warmup() -> None:
    all_sessions = _weekdays(date(2026, 1, 5), 60)
    warmup_sessions = all_sessions[:30]
    labels = {("A", s): 0.05 for s in warmup_sessions}
    forecasts = _warm_up_forecasts("gate-check-2", "A", warmup_sessions)

    decision_session = all_sessions[35]
    large_forecast = pl.concat([
        forecasts,
        pl.DataFrame(
            [{
                "run_id": "gate-check-2", "instrument_id": "A",
                "decision_session": decision_session,
                "horizon_sessions": 5, "q10": 0.05, "q50": 0.20, "q90": 0.22,
                "sector_baseline": 0.20, "model_version": "lgbm-quantile-v1",
            }],
            schema=FORECASTS_SCHEMA,
        ),
    ])
    policy = build_decision_policy(large_forecast, labels, all_sessions)

    weights = policy(_ctx(decision_session, price=100.0))
    assert weights.get("A", 0.0) > 0.0  # ACT -- a 20% expected-return name clears the hurdle
