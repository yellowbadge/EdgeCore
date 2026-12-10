"""Non-competing reference policies (blueprint §02 Benchmark contract):
"Also report a no-trade/current holdings reference and an index
buy-and-hold reference where appropriate." Neither is one of the ranked
A-F arms -- they're sanity-check floors a real arm should beat.

Both policies work in weight space because that's what PolicyFn returns,
but the engine re-derives target *shares* from a returned weight at every
decision session (weight * nav // price). Returning the same weight every
week therefore does NOT hold a position fixed -- price drift changes what
share count that weight implies, so it would silently re-rebalance every
week. True buy-and-hold has to recompute, each week, the weight that
reproduces the share count bought on day one.
"""

from __future__ import annotations

from edgecore.policy.constants import CASH_FLOOR
from edgecore.simulate.costs import round_half_up_paise
from edgecore.simulate.engine import DecisionContext, PolicyFn


def build_no_trade_policy() -> PolicyFn:
    """Never allocates anything. Starting from an all-cash portfolio (as
    every synthetic backtest here does), this is a flat zero-return line --
    the cost of never having made the initial trade at all."""

    def policy(_ctx: DecisionContext) -> dict[str, float]:
        return {}

    return policy


def build_index_buy_and_hold_policy() -> PolicyFn:
    """Equal-weights the universe once, on the first decision session with
    priced names, then holds those share counts forever."""
    shares_by_instrument: dict[str, int] = {}

    def policy(ctx: DecisionContext) -> dict[str, float]:
        if not shares_by_instrument and ctx.universe:
            equal_weight = (1.0 - CASH_FLOOR) / len(ctx.universe)
            target_notional_paise = round_half_up_paise(equal_weight * ctx.nav_paise)
            for instrument_id in ctx.universe:
                bar = ctx.price_lookup.get((instrument_id, ctx.decision_session))
                if bar is None or bar.raw_close is None:
                    continue
                price_paise = round_half_up_paise(bar.raw_close * 100)
                if price_paise > 0:
                    shares_by_instrument[instrument_id] = target_notional_paise // price_paise

        target_weights: dict[str, float] = {}
        if ctx.nav_paise == 0:
            return target_weights
        for instrument_id, shares in shares_by_instrument.items():
            bar = ctx.price_lookup.get((instrument_id, ctx.decision_session))
            if bar is None or bar.raw_close is None:
                continue
            price_paise = round_half_up_paise(bar.raw_close * 100)
            target_weights[instrument_id] = (shares * price_paise) / ctx.nav_paise
        return target_weights

    return policy
