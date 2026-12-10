from __future__ import annotations

from datetime import date, datetime

import pytest

from edgecore.data.time_contract import POST_CLOSE_CUTOFF_TIME
from edgecore.policy.constants import CASH_FLOOR, NAME_CAP
from edgecore.policy.decide import (
    RISK_AVERSION,
    _candidate_weights,
    _cost_fraction,
    _prior_weight,
    forecast_utility,
)
from edgecore.simulate.costs import DEFAULT_COST_PROFILES, fee_paise
from edgecore.simulate.engine import BarRow, DecisionContext


def test_forecast_utility_matches_hand_calculation() -> None:
    # U = q50 - 0.5 * (q90 - q50)
    result = forecast_utility(q10=-0.02, q50=0.03, q90=0.07)
    assert result == pytest.approx(0.03 - RISK_AVERSION * (0.07 - 0.03))


def test_forecast_utility_ignores_q10() -> None:
    a = forecast_utility(q10=-0.5, q50=0.03, q90=0.07)
    b = forecast_utility(q10=0.5, q50=0.03, q90=0.07)
    assert a == b


def test_candidate_weights_proportional_among_positive_utilities() -> None:
    # Enough filler names that A/B's shares stay well under NAME_CAP, so the
    # cap doesn't mask the proportionality this test is actually checking.
    utilities = {"A": 0.01, "B": 0.02, "C": -0.01}
    utilities.update({f"filler{i}": 0.05 for i in range(18)})

    weights = _candidate_weights(utilities)
    assert "C" not in weights
    assert weights["B"] == pytest.approx(weights["A"] * 2)
    assert sum(weights.values()) <= 1.0 - CASH_FLOOR + 1e-9


def test_candidate_weights_caps_at_name_cap() -> None:
    weights = _candidate_weights({"A": 100.0, "B": 0.001})
    assert weights["A"] == pytest.approx(NAME_CAP)


def test_candidate_weights_empty_when_no_positive_utility() -> None:
    assert _candidate_weights({"A": -0.1, "B": 0.0}) == {}


def test_cost_fraction_zero_when_no_change() -> None:
    profile = DEFAULT_COST_PROFILES[0]
    assert _cost_fraction(0.0, profile, nav_paise=1_000_000) == 0.0


def test_cost_fraction_matches_hand_calculation() -> None:
    profile = DEFAULT_COST_PROFILES[0]
    nav_paise = 10_000_000  # INR 1,00,000
    weight_delta = 0.10  # buying 10% of NAV
    notional_paise = round(weight_delta * nav_paise)
    expected_fee = fee_paise(profile, "buy", notional_paise)
    assert _cost_fraction(weight_delta, profile, nav_paise) == pytest.approx(
        expected_fee / nav_paise
    )


def test_cost_fraction_sell_side_for_negative_delta() -> None:
    profile = DEFAULT_COST_PROFILES[0]
    # STT applies sell-side only -- a sell should cost more than an equal-size
    # buy under this profile (stt_bps=10 > stamp_duty_bps=1).
    buy_cost = _cost_fraction(0.10, profile, nav_paise=10_000_000)
    sell_cost = _cost_fraction(-0.10, profile, nav_paise=10_000_000)
    assert sell_cost > buy_cost


def _ctx(positions: dict[str, int], nav_paise: int, price: float | None) -> DecisionContext:
    session = date(2026, 1, 9)
    price_lookup = {}
    if price is not None:
        price_lookup[("A", session)] = BarRow(
            raw_open=price, raw_close=price,
            known_at=datetime.combine(session, POST_CLOSE_CUTOFF_TIME),
        )
    return DecisionContext(
        decision_session=session,
        cutoff_at=datetime.combine(session, POST_CLOSE_CUTOFF_TIME),
        positions=positions,
        cash_paise=0,
        nav_paise=nav_paise,
        price_lookup=price_lookup,
        universe=["A"],
    )


def test_prior_weight_matches_hand_calculation() -> None:
    # 50 shares at INR 100.00 (10000 paise) = 500000 paise / nav 1000000 = 0.5
    ctx = _ctx(positions={"A": 50}, nav_paise=1_000_000, price=100.0)
    assert _prior_weight(ctx, "A") == pytest.approx(0.5)


def test_prior_weight_zero_when_no_position() -> None:
    ctx = _ctx(positions={}, nav_paise=1_000_000, price=100.0)
    assert _prior_weight(ctx, "A") == 0.0


def test_prior_weight_zero_when_price_unknown() -> None:
    ctx = _ctx(positions={"A": 50}, nav_paise=1_000_000, price=None)
    assert _prior_weight(ctx, "A") == 0.0
