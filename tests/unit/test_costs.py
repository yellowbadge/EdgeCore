"""Dated cost profile: fee arithmetic and effective-date selection."""

from __future__ import annotations

from datetime import date

import pytest

from edgecore.simulate.costs import (
    DEFAULT_COST_PROFILES,
    CostProfile,
    fee_paise,
    find_profile,
    round_half_up_paise,
)


def test_find_profile_selects_covering_profile() -> None:
    profile = find_profile(date(2026, 1, 15))
    assert profile.name == "research_default_v1"


def test_find_profile_raises_when_no_profile_covers_date() -> None:
    with pytest.raises(ValueError):
        find_profile(date(1999, 1, 1))


def test_buy_fee_excludes_stt_includes_stamp_duty() -> None:
    profile = DEFAULT_COST_PROFILES[0]
    notional = 1_000_000  # 10,000.00 INR in paise
    fee = fee_paise(profile, "buy", notional)
    # buy side: brokerage(0) + gst(0) + exchange_txn + sebi_fee(0) + stamp_duty + slippage
    expected = round_half_up_paise(
        notional * profile.exchange_txn_bps / 10_000
        + notional * profile.stamp_duty_bps / 10_000
        + notional * profile.slippage_bps_baseline / 10_000
    )
    assert fee == expected


def test_sell_fee_includes_stt_excludes_stamp_duty() -> None:
    profile = DEFAULT_COST_PROFILES[0]
    notional = 1_000_000
    fee = fee_paise(profile, "sell", notional)
    expected = round_half_up_paise(
        notional * profile.exchange_txn_bps / 10_000
        + notional * profile.stt_bps / 10_000
        + notional * profile.slippage_bps_baseline / 10_000
    )
    assert fee == expected


def test_stressed_slippage_is_higher_than_baseline() -> None:
    profile = DEFAULT_COST_PROFILES[0]
    notional = 1_000_000
    baseline = fee_paise(profile, "buy", notional, stressed=False)
    stressed = fee_paise(profile, "buy", notional, stressed=True)
    assert stressed > baseline


def test_rejects_invalid_side() -> None:
    profile = DEFAULT_COST_PROFILES[0]
    with pytest.raises(ValueError):
        fee_paise(profile, "hold", 1_000_000)


def test_rejects_negative_notional() -> None:
    profile = DEFAULT_COST_PROFILES[0]
    with pytest.raises(ValueError):
        fee_paise(profile, "buy", -1)


def test_round_half_up_paise_ties_away_from_zero() -> None:
    assert round_half_up_paise(2.5) == 3
    assert round_half_up_paise(2.4) == 2
    assert round_half_up_paise(-2.5) == -3


def test_zero_notional_has_zero_fee() -> None:
    profile = DEFAULT_COST_PROFILES[0]
    assert fee_paise(profile, "buy", 0) == 0
    assert fee_paise(profile, "sell", 0) == 0


def test_covers_handles_open_ended_profile() -> None:
    profile = CostProfile(
        name="test", effective_from=date(2020, 1, 1), effective_to=None,
        brokerage_bps=0, stt_bps=0, stamp_duty_bps=0, exchange_txn_bps=0,
        sebi_fee_bps=0, gst_bps_of_brokerage=0, slippage_bps_baseline=0,
        slippage_bps_stressed=0,
    )
    assert profile.covers(date(2099, 1, 1))
    assert not profile.covers(date(2019, 12, 31))
