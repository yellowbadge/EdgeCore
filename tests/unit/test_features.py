from __future__ import annotations

import statistics
from datetime import date, datetime, timedelta

import polars as pl
import pytest

from edgecore.data.contracts import BARS_SCHEMA
from edgecore.data.fixtures import generate_synthetic_bundle
from edgecore.data.time_contract import POST_CLOSE_CUTOFF_TIME
from edgecore.features.builder import build_features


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
            "volume": 1000 + i * 10,
            "flags": [],
        }
        for i, (session, close) in enumerate(zip(sessions, closes, strict=True))
    ]


def test_ret_5s_matches_hand_calculation() -> None:
    sessions = _weekdays(date(2026, 1, 5), 10)
    closes = [100.0 + i for i in range(10)]  # 100..109
    bars = pl.DataFrame(_bars_for("A", sessions, closes), schema=BARS_SCHEMA)

    features = build_features(bars, decision_sessions=[sessions[-1]], universe=["A"])
    row = features.row(0, named=True)
    # close[-1]=109, close[-1-5]=104 -> (109/104) - 1
    assert row["features"]["ret_5s"] == pytest.approx(109.0 / 104.0 - 1.0)


def test_ret_60s_none_with_insufficient_history() -> None:
    sessions = _weekdays(date(2026, 1, 5), 10)
    closes = [100.0] * 10
    bars = pl.DataFrame(_bars_for("A", sessions, closes), schema=BARS_SCHEMA)

    features = build_features(bars, decision_sessions=[sessions[-1]], universe=["A"])
    assert features.row(0, named=True)["features"]["ret_60s"] is None


def test_no_lookahead_future_bars_dont_affect_past_decision() -> None:
    sessions = _weekdays(date(2026, 1, 5), 30)
    closes = [100.0 + i for i in range(30)]
    bars = pl.DataFrame(_bars_for("A", sessions, closes), schema=BARS_SCHEMA)
    decision_session = sessions[24]

    full = build_features(bars, decision_sessions=[decision_session], universe=["A"])
    truncated_bars = bars.filter(pl.col("session") <= decision_session)
    truncated = build_features(truncated_bars, decision_sessions=[decision_session], universe=["A"])

    assert full.row(0, named=True)["features"] == truncated.row(0, named=True)["features"]


def test_no_row_when_instrument_has_no_matured_history() -> None:
    sessions = _weekdays(date(2026, 1, 5), 5)
    bars = pl.DataFrame(_bars_for("A", sessions, [100.0] * 5), schema=BARS_SCHEMA)
    decision_session = sessions[-1]

    features = build_features(bars, decision_sessions=[decision_session], universe=["A", "B"])
    assert features["instrument_id"].to_list() == ["A"]


def test_peer_relative_momentum_against_hand_calculated_median() -> None:
    sessions = _weekdays(date(2026, 1, 5), 25)
    closes_c = [100.0 - i * 0.5 for i in range(25)]
    bars = pl.concat([
        pl.DataFrame(_bars_for("A", sessions, [100.0 + i for i in range(25)]), schema=BARS_SCHEMA),
        pl.DataFrame(_bars_for("B", sessions, [100.0] * 25), schema=BARS_SCHEMA),
        pl.DataFrame(_bars_for("C", sessions, closes_c), schema=BARS_SCHEMA),
    ])
    decision_session = sessions[-1]

    features = build_features(bars, decision_sessions=[decision_session], universe=["A", "B", "C"])
    ret20_by_id = {
        row["instrument_id"]: row["features"]["ret_20s"] for row in features.iter_rows(named=True)
    }
    median = statistics.median(ret20_by_id.values())
    for row in features.iter_rows(named=True):
        expected = ret20_by_id[row["instrument_id"]] - median
        assert row["features"]["peer_relative_momentum"] == pytest.approx(expected)


def test_split_does_not_appear_as_a_fake_return() -> None:
    """A 2-for-1 split halves raw_close but not adjusted_close -- momentum
    must be computed off the adjusted series or it reads as a -50% crash."""
    bundle = generate_synthetic_bundle(seed=7, n_instruments=4)
    universe = [inst.instrument_id for inst in bundle.universe]
    split_session = bundle.split_session
    idx = bundle.sessions.index(split_session)
    decision_session = bundle.sessions[min(idx + 1, len(bundle.sessions) - 1)]

    features = build_features(bundle.bars, decision_sessions=[decision_session], universe=universe)
    row = features.filter(pl.col("instrument_id") == bundle.split_instrument_id).row(0, named=True)
    ret_5s = row["features"]["ret_5s"]
    if ret_5s is not None:
        assert ret_5s > -0.3  # nowhere near the -50% a raw-price split would show


def test_max_source_known_at_is_latest_matured_known_at() -> None:
    sessions = _weekdays(date(2026, 1, 5), 10)
    closes = [100.0] * 10
    bars = pl.DataFrame(_bars_for("A", sessions, closes), schema=BARS_SCHEMA)
    decision_session = sessions[-1]

    features = build_features(bars, decision_sessions=[decision_session], universe=["A"])
    expected = datetime.combine(decision_session, POST_CLOSE_CUTOFF_TIME)
    assert features.row(0, named=True)["max_source_known_at"] == expected
