"""Builds a frozen `PolicyFn` from a CLI-selectable name, over one fixture
bundle's bars/sessions/universe (Week 10: CLI wiring for the champion-policy
run loop).

Mirrors the benchmark runner's arm names (`src/edgecore/reports/benchmark.py`)
so a champion selected from a `bench run --persist-db` comparison can be
re-created here by the same name, rather than hand-wired in Python. Each
policy needs different supporting data up front -- momentum needs none,
the LightGBM-backed ones need a walk-forward forecast computed once over
the whole bars history before any decision can use it.
"""

from __future__ import annotations

from collections.abc import Sequence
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
from edgecore.policy.decide import HurdleMode, build_decision_policy
from edgecore.simulate.engine import PolicyFn, weekly_decision_sessions

POLICY_NAMES = (
    "A_momentum",
    "B_topk_lgbm",
    "C_fixed_rebalance",
    "D_fixed_hurdle",
    "E_adaptive_hurdle",
)
"""Same names as the benchmark runner's arms -- see module docstring."""

_HURDLE_MODE_BY_NAME: dict[str, HurdleMode] = {
    "C_fixed_rebalance": "always_act",
    "D_fixed_hurdle": "fixed",
    "E_adaptive_hurdle": "adaptive",
}


def build_named_policy(
    name: str,
    *,
    bars: pl.DataFrame,
    sessions: Sequence[date],
    universe: Sequence[str],
    top_k: int,
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
) -> PolicyFn:
    """Build the named policy, computing whatever it needs up front.

    TODO(human): implement the dispatch. `name` is one of POLICY_NAMES
    (raise ValueError otherwise). `sessions`/`decision_sessions` below are
    already computed; `top_k` and `horizon_sessions` are already
    validated by Typer's CLI option types.

    Guidance:
    - "A_momentum" needs nothing precomputed: `build_momentum_policy(top_k)`.
    - "B_topk_lgbm" needs a `ForecastScoreModel` built from
      `walk_forward_forecasts(...)`, then `build_topk_policy(score_model, top_k)`.
    - "C_fixed_rebalance" / "D_fixed_hurdle" / "E_adaptive_hurdle" all need
      both `walk_forward_forecasts(...)` and `build_labels(...)` (same
      `horizon_sessions` for both), then
      `build_decision_policy(forecasts, labels, sessions, hurdle_mode=...)`
      with the hurdle_mode from `_HURDLE_MODE_BY_NAME[name]`.
    """
    sessions = list(sessions)
    universe = list(universe)
    decision_sessions = sorted(weekly_decision_sessions(sessions))

    if name == "A_momentum":
        return build_momentum_policy(top_k)

    if name == "B_topk_lgbm":
        forecasts = walk_forward_forecasts(
            name, bars, sessions, decision_sessions, universe, horizon_sessions=horizon_sessions
        )
        return build_topk_policy(ForecastScoreModel(forecasts), top_k)

    if name in _HURDLE_MODE_BY_NAME:
        forecasts = walk_forward_forecasts(
            name, bars, sessions, decision_sessions, universe, horizon_sessions=horizon_sessions
        )
        labels = build_labels(bars, sessions, decision_sessions, universe, horizon_sessions)
        return build_decision_policy(
            forecasts, labels, sessions, hurdle_mode=_HURDLE_MODE_BY_NAME[name]
        )

    raise ValueError(f"unknown policy name {name!r}; expected one of {POLICY_NAMES}")
