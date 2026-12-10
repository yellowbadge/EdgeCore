"""Comparable-arm benchmark runner (blueprint §02 Benchmark contract, §06
Week 4 "Benchmark and reporting"):

    Run A: momentum reference; B: plain LightGBM ranking plus fixed top-K;
    C: same quantile forecasts with fixed weekly rebalancing; D: same
    forecasts and cost-aware optimizer with fixed hurdle; E: same as D
    with adaptive hurdle ... Also report a no-trade/current holdings
    reference and an index buy-and-hold reference where appropriate. The
    primary comparison is E versus D; only this isolates the adaptive
    gate.

Every arm here runs against identical bars, universe, cost profile,
forecasts and labels -- the one deliberate exception is Run A/B, which
use their own ranking logic rather than the quantile forecaster, exactly
as the blueprint specifies ("plain LightGBM ranking plus fixed top-K", no
forecast-utility/hurdle machinery involved).

F ("a stronger Qlib model, e.g. HIST") is out of scope here: the
blueprint only asks for it "if it can be adapted to identical inputs
without advantaging a side," and this project has no real market data
yet (only synthetic fixtures) for a Qlib integration to have data parity
against -- see DECISIONS.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date

import polars as pl

from edgecore.models.lgbm_forecast import (
    DEFAULT_HORIZON_SESSIONS,
    ForecastScoreModel,
    build_labels,
    walk_forward_forecasts,
)
from edgecore.models.momentum import build_momentum_policy
from edgecore.models.topk_lgbm import build_topk_policy
from edgecore.policy.decide import build_decision_policy
from edgecore.policy.references import build_index_buy_and_hold_policy, build_no_trade_policy
from edgecore.reports.bootstrap import (
    BootstrapResult,
    frozen_bootstrap_protocol,
    paired_block_bootstrap,
)
from edgecore.reports.metrics import (
    cost_drag_summary,
    daily_net_returns,
    max_drawdown_summary,
    net_sharpe,
    one_way_turnover_summary,
)
from edgecore.reports.splits import PurgedSplit, purged_splits
from edgecore.simulate.engine import PolicyFn, run_backtest, weekly_decision_sessions

DEFAULT_TOP_K = 5
"""Benchmark-runner default for Run A/B's fixed top-K -- a plumbing
default, not a founder-approved production limit; see DECISIONS.md."""


@dataclass(frozen=True, slots=True)
class ArmMetrics:
    name: str
    net_sharpe: float | None
    one_way_turnover: float
    max_drawdown: float
    cost_drag: float
    daily_net_returns: list[float] = field(repr=False)


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    split: PurgedSplit
    arms: dict[str, ArmMetrics]
    primary_comparison: BootstrapResult  # Run E vs Run D, over the test split


def _arm_metrics(name: str, portfolio_daily: pl.DataFrame, test_sessions: set[date]) -> ArmMetrics:
    test_rows = portfolio_daily.filter(pl.col("session").is_in(list(test_sessions))).sort("session")
    returns = daily_net_returns(test_rows)
    return ArmMetrics(
        name=name,
        net_sharpe=net_sharpe(returns),
        one_way_turnover=one_way_turnover_summary(test_rows),
        max_drawdown=max_drawdown_summary(test_rows),
        cost_drag=cost_drag_summary(test_rows),
        daily_net_returns=returns,
    )


def run_benchmark(
    bars: pl.DataFrame,
    sessions: Sequence[date],
    universe: Sequence[str],
    starting_cash_paise: int,
    *,
    top_k: int = DEFAULT_TOP_K,
    train_frac: float = 0.5,
    tune_frac: float = 0.25,
    embargo_sessions: int = DEFAULT_HORIZON_SESSIONS,
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
    stressed_costs: bool = False,
) -> BenchmarkReport:
    if embargo_sessions < horizon_sessions:
        raise ValueError(
            "embargo_sessions must be >= horizon_sessions (blueprint: "
            "'a five-session embargo or longer if label span requires')"
        )

    sessions = list(sessions)
    universe = list(universe)
    split = purged_splits(
        sessions, train_frac=train_frac, tune_frac=tune_frac, embargo_sessions=embargo_sessions
    )
    test_sessions = set(split.test)
    decision_sessions = sorted(weekly_decision_sessions(sessions))

    # Forecasts/labels are computed once, walk-forward, over the whole
    # history -- the forecaster already refuses to train on a label the
    # current decision session can't yet know (see test_lgbm_forecast.py),
    # so every arm below gets the same identical forecast at every
    # session regardless of which split that session falls in. The split
    # only governs which sessions' *results* get reported.
    forecasts = walk_forward_forecasts(
        "benchmark", bars, sessions, decision_sessions, universe, horizon_sessions=horizon_sessions
    )
    labels = build_labels(bars, sessions, decision_sessions, universe, horizon_sessions)
    score_model = ForecastScoreModel(forecasts)

    def run_arm(name: str, policy: PolicyFn) -> ArmMetrics:
        _ledger, portfolio_daily = run_backtest(
            name, bars, sessions, policy, starting_cash_paise, universe,
            stressed_costs=stressed_costs,
        )
        return _arm_metrics(name, portfolio_daily, test_sessions)

    arms = {
        "A_momentum": run_arm("A_momentum", build_momentum_policy(top_k)),
        "B_topk_lgbm": run_arm("B_topk_lgbm", build_topk_policy(score_model, top_k)),
        "C_fixed_rebalance": run_arm(
            "C_fixed_rebalance",
            build_decision_policy(forecasts, labels, sessions, hurdle_mode="always_act"),
        ),
        "D_fixed_hurdle": run_arm(
            "D_fixed_hurdle",
            build_decision_policy(forecasts, labels, sessions, hurdle_mode="fixed"),
        ),
        "E_adaptive_hurdle": run_arm(
            "E_adaptive_hurdle",
            build_decision_policy(forecasts, labels, sessions, hurdle_mode="adaptive"),
        ),
        "no_trade_reference": run_arm("no_trade_reference", build_no_trade_policy()),
        "index_buy_and_hold_reference": run_arm(
            "index_buy_and_hold_reference", build_index_buy_and_hold_policy()
        ),
    }

    block_length, n_resamples = frozen_bootstrap_protocol()
    primary_comparison = paired_block_bootstrap(
        arms["E_adaptive_hurdle"].daily_net_returns,
        arms["D_fixed_hurdle"].daily_net_returns,
        block_length=block_length,
        n_resamples=n_resamples,
    )

    return BenchmarkReport(split=split, arms=arms, primary_comparison=primary_comparison)
