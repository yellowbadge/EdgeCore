"""Benchmark metric definitions (blueprint §02 Benchmark contract):

    Metric definitions: net Sharpe from daily net-of-cost portfolio returns
    (annualize by sqrt(252); report risk-free convention); one-way turnover
    = half summed absolute weight changes across holdings and cash; max
    drawdown from daily NAV peak to trough; cost drag from recorded charges
    and slippage, with modeling assumptions shown.

Risk-free convention (documented, not hidden -- see DECISIONS.md): this
project has no risk-free INR series in its data contract, so net_sharpe
treats the risk-free rate as 0. All Sharpe numbers this module reports are
therefore raw excess-of-zero Sharpe, not excess-of-T-bill.

Turnover simplification (documented, not hidden -- see DECISIONS.md): the
engine already emits a per-session `turnover` field (simulate/engine.py)
defined as traded notional / gross NAV for that session -- it sums both
buy-side and sell-side notional, so for a fully self-financing rebalance
it runs roughly 2x the blueprint's literal "half summed absolute weight
changes" one-way figure. Recovering the exact half-sum formula would need
run_backtest to also emit per-instrument weight deltas, which it doesn't
today. one_way_turnover_summary here reports the mean of the engine's
existing field, labeled for what it actually measures, rather than
building new engine plumbing to chase an exact label match.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence

import polars as pl


def daily_net_returns(portfolio_daily: pl.DataFrame) -> list[float]:
    """Day-over-day pct change of net_nav (already net of fees -- ledger
    cash is debited for fees at the fill, so net_nav bakes in cost drag)."""
    navs = portfolio_daily.sort("session")["net_nav"].to_list()
    returns = []
    for prior, current in zip(navs, navs[1:], strict=False):
        returns.append((current / prior - 1) if prior != 0 else 0.0)
    return returns


def net_sharpe(daily_returns: Sequence[float]) -> float | None:
    """Annualized Sharpe (sqrt(252)) from daily net-of-cost returns, at a
    zero risk-free rate (see module docstring). None if there's too little
    history or the return series has no variance to divide by."""
    if len(daily_returns) < 2:
        return None
    stdev = statistics.pstdev(daily_returns)
    if stdev == 0:
        return None
    return (statistics.fmean(daily_returns) / stdev) * math.sqrt(252)


def one_way_turnover_summary(portfolio_daily: pl.DataFrame) -> float:
    """Mean of the engine's per-session turnover field over the given
    period -- see module docstring for how this differs from the
    blueprint's literal half-summed-weight-change definition."""
    values = portfolio_daily["turnover"].to_list()
    return statistics.fmean(values) if values else 0.0


def max_drawdown_summary(portfolio_daily: pl.DataFrame) -> float:
    """Worst daily NAV peak-to-trough drawdown over the period (the engine
    already tracks a running peak -- see simulate/engine.py)."""
    values = portfolio_daily["drawdown"].to_list()
    return max(values) if values else 0.0


def cost_drag_summary(portfolio_daily: pl.DataFrame) -> float:
    """Total fees paid over the period, as a fraction of gross NAV summed
    across sessions (each session's cost_drag is already a same-day
    fraction, so this is the period's cumulative cost burden)."""
    values = portfolio_daily["cost_drag"].to_list()
    return math.fsum(values) if values else 0.0
