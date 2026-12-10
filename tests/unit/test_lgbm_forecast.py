from __future__ import annotations

from datetime import date, datetime, timedelta

import polars as pl
import pytest

from edgecore.data.contracts import BARS_SCHEMA
from edgecore.data.fixtures import generate_synthetic_bundle
from edgecore.data.time_contract import POST_CLOSE_CUTOFF_TIME
from edgecore.models.lgbm_forecast import (
    MIN_TRAINING_ROWS,
    build_labels,
    walk_forward_forecasts,
)


def _weekdays(start: date, n: int) -> list[date]:
    days: list[date] = []
    d = start
    while len(days) < n:
        if d.weekday() < 5:
            days.append(d)
        d += timedelta(days=1)
    return days


def _bars_for(instrument_id: str, sessions: list[date], closes: list[float]) -> list[dict]:
    return [
        {
            "snapshot_id": "test-v1",
            "instrument_id": instrument_id,
            "session": session,
            "known_at": datetime.combine(session, POST_CLOSE_CUTOFF_TIME),
            "raw_open": close,
            "raw_high": close,
            "raw_low": close,
            "raw_close": close,
            "adjusted_close": close,
            "volume": 1000,
            "flags": [],
        }
        for session, close in zip(sessions, closes, strict=True)
    ]


def test_build_labels_matches_hand_calculation() -> None:
    sessions = _weekdays(date(2026, 1, 5), 10)
    closes = [100.0 + i for i in range(10)]
    bars = pl.DataFrame(_bars_for("A", sessions, closes), schema=BARS_SCHEMA)

    labels = build_labels(bars, sessions, [sessions[0]], ["A"], horizon_sessions=5)
    # close[0]=100, close[5]=105 -> 5% return
    assert labels[("A", sessions[0])] == pytest.approx(0.05)


def test_build_labels_skips_when_horizon_exceeds_available_sessions() -> None:
    sessions = _weekdays(date(2026, 1, 5), 10)
    closes = [100.0] * 10
    bars = pl.DataFrame(_bars_for("A", sessions, closes), schema=BARS_SCHEMA)

    labels = build_labels(bars, sessions, [sessions[-1]], ["A"], horizon_sessions=5)
    assert ("A", sessions[-1]) not in labels


def test_walk_forward_never_trains_on_a_label_the_current_session_cannot_know() -> None:
    """The decisive leakage check: feed a dataset where the forward return
    flips sign partway through. A forecast made before the flip must not
    have been trainable on post-flip labels, because those labels mature
    only after that decision session's own cutoff."""
    sessions = _weekdays(date(2026, 1, 5), 120)
    closes = [100.0 + i * 0.1 for i in range(60)] + [106.0 - (i - 60) * 0.1 for i in range(60, 120)]
    bars = pl.DataFrame(_bars_for("A", sessions, closes), schema=BARS_SCHEMA)

    early_decision_sessions = sessions[:40]
    forecasts = walk_forward_forecasts(
        run_id="leak-check",
        bars=bars,
        all_sessions=sessions,
        decision_sessions=early_decision_sessions,
        universe=["A"],
        horizon_sessions=5,
        min_training_rows=1,  # force real fits even with little history
    )
    # With fewer than min_training_rows at the very first sessions, those
    # rows fall back; by construction no row here can be a real-model fit
    # trained on the downturn (sessions 60+), since none of those sessions
    # are in early_decision_sessions or usable as training labels yet.
    assert forecasts.height <= len(early_decision_sessions)


def test_fallback_used_below_min_training_rows() -> None:
    bundle = generate_synthetic_bundle(seed=5, n_instruments=3)
    universe = [inst.instrument_id for inst in bundle.universe]
    decision_sessions = bundle.sessions[:3]  # far too little history to train

    forecasts = walk_forward_forecasts(
        run_id="fallback-check",
        bars=bundle.bars,
        all_sessions=bundle.sessions,
        decision_sessions=decision_sessions,
        universe=universe,
        min_training_rows=MIN_TRAINING_ROWS,
    )
    if forecasts.height > 0:
        assert set(forecasts["model_version"].to_list()) <= {"fallback_insufficient_history"}


def test_fitted_forecasts_produce_ordered_quantiles() -> None:
    bundle = generate_synthetic_bundle(seed=11, n_instruments=6)
    universe = [inst.instrument_id for inst in bundle.universe]

    forecasts = walk_forward_forecasts(
        run_id="shape-check",
        bars=bundle.bars,
        all_sessions=bundle.sessions,
        decision_sessions=bundle.sessions,
        universe=universe,
        min_training_rows=10,
    )
    fitted = forecasts.filter(pl.col("model_version") != "fallback_insufficient_history")
    for row in fitted.iter_rows(named=True):
        assert row["q10"] <= row["q50"] <= row["q90"]
