"""Dated fee/tax profile and slippage assumptions (blueprint §02 Simulator).

"Estimate costs using dated fees/taxes in a configurable profile plus
adverse slippage assumptions; report baseline and stressed assumptions."

Rates below are a simplified, illustrative approximation of NSE cash-equity
delivery costs (brokerage, STT, stamp duty, exchange transaction charges,
SEBI turnover fee, GST on brokerage) for a discount-broker-like profile --
NOT validated against a specific broker's live rate card. This is a research
default, not a claim about real trading costs; see DECISIONS.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

BPS = 1  # basis points; 1 bps = 1 / 10_000


@dataclass(frozen=True, slots=True)
class CostProfile:
    name: str
    effective_from: date
    effective_to: date | None  # None = still current
    brokerage_bps: int
    stt_bps: int  # securities transaction tax; levied on sell-side for delivery
    stamp_duty_bps: int  # levied on buy-side
    exchange_txn_bps: int
    sebi_fee_bps: int
    gst_bps_of_brokerage: int  # GST, expressed as bps of the brokerage amount
    slippage_bps_baseline: int
    slippage_bps_stressed: int

    def covers(self, session: date) -> bool:
        if session < self.effective_from:
            return False
        return self.effective_to is None or session <= self.effective_to


# Default research profile. All figures are placeholders pending the
# founder's dependency/data-rights review (see DECISIONS.md) -- do not treat
# as investment-grade cost estimates.
DEFAULT_COST_PROFILES: tuple[CostProfile, ...] = (
    CostProfile(
        name="research_default_v1",
        effective_from=date(2020, 1, 1),
        effective_to=None,
        brokerage_bps=0,  # many discount brokers charge zero/flat-fee delivery brokerage
        stt_bps=10,  # 0.10% STT on sell-side delivery trades
        stamp_duty_bps=1,  # ~0.015% rounds to 1-2 bps; kept conservative at 1
        exchange_txn_bps=3,  # NSE transaction charges, approx
        sebi_fee_bps=0,  # negligible (~0.0001%); rounds to 0 at integer bps
        gst_bps_of_brokerage=1800,  # 18% GST, expressed as bps *of brokerage*, not of notional
        slippage_bps_baseline=5,
        slippage_bps_stressed=25,
    ),
)


def find_profile(
    session: date, profiles: tuple[CostProfile, ...] = DEFAULT_COST_PROFILES
) -> CostProfile:
    for profile in profiles:
        if profile.covers(session):
            return profile
    raise ValueError(f"No cost profile covers session {session}")


def round_half_up_paise(value: float) -> int:
    """Round fractional paise to the nearest whole paisa, ties away from zero."""
    if value >= 0:
        return int(value + 0.5)
    return -int(-value + 0.5)


def fee_paise(
    profile: CostProfile,
    side: str,
    notional_paise: int,
    *,
    stressed: bool = False,
) -> int:
    """Total fee for one fill, in integer paise.

    `notional_paise` is `quantity * price_paise`, always non-negative.
    Brokerage/exchange/SEBI charges apply both sides; STT is sell-side only;
    stamp duty is buy-side only (NSE delivery convention).
    """
    if side not in ("buy", "sell"):
        raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
    if notional_paise < 0:
        raise ValueError("notional_paise must be non-negative")

    brokerage = notional_paise * profile.brokerage_bps / 10_000
    gst = brokerage * profile.gst_bps_of_brokerage / 10_000
    exchange_txn = notional_paise * profile.exchange_txn_bps / 10_000
    sebi_fee = notional_paise * profile.sebi_fee_bps / 10_000
    stt = notional_paise * profile.stt_bps / 10_000 if side == "sell" else 0.0
    stamp_duty = notional_paise * profile.stamp_duty_bps / 10_000 if side == "buy" else 0.0
    slippage_bps = profile.slippage_bps_stressed if stressed else profile.slippage_bps_baseline
    slippage = notional_paise * slippage_bps / 10_000

    total = brokerage + gst + exchange_txn + sebi_fee + stt + stamp_duty + slippage
    return round_half_up_paise(total)
