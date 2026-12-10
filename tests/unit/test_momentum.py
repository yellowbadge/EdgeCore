"""Tests for the momentum baseline plumbing (trailing_return, rank_candidates).

top_k_target_weights is a TODO(human) in models/momentum.py; those tests are
added once that's filled in.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest

from edgecore.data.time_contract import POST_CLOSE_CUTOFF_TIME
from edgecore.models.momentum import (
    RankedCandidate,
    rank_candidates,
    top_k_target_weights,
    trailing_return,
)
from edgecore.simulate.engine import BarRow, DecisionContext


def _ctx_with_prices(
    prices: dict[date, float], decision_session: date, instrument_id: str = "A"
) -> DecisionContext:
    price_lookup = {
        (instrument_id, session): BarRow(
            raw_open=price, raw_close=price,
            known_at=datetime.combine(session, POST_CLOSE_CUTOFF_TIME),
        )
        for session, price in prices.items()
    }
    return DecisionContext(
        decision_session=decision_session,
        cutoff_at=datetime.combine(decision_session, POST_CLOSE_CUTOFF_TIME),
        positions={},
        cash_paise=0,
        nav_paise=0,
        price_lookup=price_lookup,
        universe=[instrument_id],
    )


def test_trailing_return_none_with_insufficient_history() -> None:
    sessions = [date(2026, 1, i) for i in range(1, 6)]  # only 5 sessions
    prices = {s: 100.0 + i for i, s in enumerate(sessions)}
    ctx = _ctx_with_prices(prices, decision_session=sessions[-1])
    assert trailing_return(ctx, "A", lookback=20) is None


def test_trailing_return_computes_pct_change_over_lookback() -> None:
    sessions = [date(2026, 1, 1) + timedelta(days=i) for i in range(25)]
    prices = {s: 100.0 for s in sessions}
    prices[sessions[-1]] = 120.0  # +20% vs 20 sessions back
    prices[sessions[-1 - 20]] = 100.0
    ctx = _ctx_with_prices(prices, decision_session=sessions[-1])
    result = trailing_return(ctx, "A", lookback=20)
    assert result == pytest.approx(0.20)


def test_trailing_return_none_when_instrument_missing_today() -> None:
    ctx = _ctx_with_prices({}, decision_session=date(2026, 1, 1))
    assert trailing_return(ctx, "A") is None


def test_rank_candidates_sorts_descending_by_score() -> None:
    ranked = rank_candidates({"A": 0.05, "B": 0.10, "C": -0.02})
    assert [c.instrument_id for c in ranked] == ["B", "A", "C"]


def test_rank_candidates_tie_breaks_by_instrument_id() -> None:
    ranked = rank_candidates({"B": 0.05, "A": 0.05})
    assert [c.instrument_id for c in ranked] == ["A", "B"]


def test_rank_candidates_empty() -> None:
    assert rank_candidates({}) == []


def test_top_k_equal_weights_positive_scores() -> None:
    ranked = [
        RankedCandidate("B", 0.10),
        RankedCandidate("A", 0.05),
        RankedCandidate("C", 0.02),
    ]
    weights = top_k_target_weights(ranked, k=2)
    assert weights == {"B": 0.5, "A": 0.5}


def test_top_k_excludes_non_positive_scores_even_within_k() -> None:
    ranked = [
        RankedCandidate("A", 0.10),
        RankedCandidate("B", 0.0),
        RankedCandidate("C", -0.05),
    ]
    weights = top_k_target_weights(ranked, k=3)
    assert weights == {"A": 1.0}


def test_top_k_empty_when_nothing_positive() -> None:
    ranked = [RankedCandidate("A", -0.01), RankedCandidate("B", 0.0)]
    assert top_k_target_weights(ranked, k=2) == {}


def test_top_k_respects_k_even_with_more_positive_candidates() -> None:
    ranked = [
        RankedCandidate("A", 0.30),
        RankedCandidate("B", 0.20),
        RankedCandidate("C", 0.10),
    ]
    weights = top_k_target_weights(ranked, k=1)
    assert weights == {"A": 1.0}


def test_top_k_weights_sum_to_one_when_full() -> None:
    ranked = [RankedCandidate(f"S{i}", 0.01 * i) for i in range(1, 6)]
    weights = top_k_target_weights(ranked, k=5)
    assert sum(weights.values()) == pytest.approx(1.0)
