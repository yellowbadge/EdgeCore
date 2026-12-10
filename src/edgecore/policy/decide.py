"""The EC-04 decision policy (blueprint §02 "Forecast, controller and
risk") -- the one arm in the benchmark that can actually refuse to trade,
unlike the momentum/top-K baselines which always rebalance to target.

    U = expected return proxy less risk penalty over a five-session horizon.
    Gain = U(candidate) - U(current) - estimated one-way trade costs.
    Propose changes only if Gain > adaptive hurdle.

Simplifying scope for this scaffold (documented, not hidden -- see
DECISIONS.md): this treats U as a per-unit-of-weight rate, so
Gain = (candidate_weight - prior_weight) * U(instrument) - cost_fraction.
A full mean-variance portfolio optimizer (cvxpy is already a dependency for
this) is a plausible later refinement, not built here -- candidate weights
come from a simpler utility-proportional allocation capped at NAME_CAP.

Calibration: a label only becomes usable once its forecast's horizon has
matured. The policy is a stateful closure so it can fold newly-matured
(forecast, realized return) pairs into a CalibrationTracker exactly once,
in the same chronological order run_backtest calls it -- never using a
label whose target session is still in the future of the current cutoff.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from typing import Literal

import polars as pl

from edgecore.models.lgbm_forecast import FALLBACK_MODEL_VERSION
from edgecore.policy.calibration import DEFAULT_TRAILING_WINDOW, CalibrationTracker
from edgecore.policy.constants import CASH_FLOOR, NAME_CAP
from edgecore.policy.hurdle import (
    FIXED_HURDLE_FLOOR,
    HurdleResult,
    compute_adaptive_hurdle,
    decide_action,
)
from edgecore.simulate.costs import CostProfile, fee_paise, find_profile, round_half_up_paise
from edgecore.simulate.engine import DecisionContext, PolicyFn

HurdleMode = Literal["always_act", "fixed", "adaptive"]
"""Selects which benchmark arm build_decision_policy produces (blueprint §02
Benchmark contract): "always_act" is Run C (same forecasts, fixed weekly
rebalancing -- no hurdle gate at all); "fixed" is Run D (cost-aware, but the
hurdle never adapts to trailing forecast error); "adaptive" is Run E, the
arm the whole benchmark exists to evaluate against D."""

RISK_AVERSION = 0.5
"""Multiple of the upper forecast spread (q90-q50) subtracted from q50.
Only upside dispersion is penalized -- q10 doesn't enter -- so a forecast
whose downside is uncertain but whose upside is tight isn't punished for
it. Tune in development only -- see DECISIONS.md."""


def forecast_utility(q10: float, q50: float, q90: float) -> float:
    """Expected return proxy less a risk penalty, from one instrument's
    quantile forecast (blueprint §02): q50 less RISK_AVERSION times the
    spread above the median (q90 - q50). q10 is unused here by design.
    """
    return q50 - RISK_AVERSION * (q90 - q50)


def _prior_weight(ctx: DecisionContext, instrument_id: str) -> float:
    shares = ctx.positions.get(instrument_id, 0)
    if shares == 0 or ctx.nav_paise == 0:
        return 0.0
    bar = ctx.price_lookup.get((instrument_id, ctx.decision_session))
    if bar is None or bar.raw_close is None:
        return 0.0
    price_paise = round_half_up_paise(bar.raw_close * 100)
    return (shares * price_paise) / ctx.nav_paise


def _cost_fraction(weight_delta: float, profile: CostProfile, nav_paise: int) -> float:
    if weight_delta == 0 or nav_paise == 0:
        return 0.0
    notional_paise = round_half_up_paise(abs(weight_delta) * nav_paise)
    side = "buy" if weight_delta > 0 else "sell"
    return fee_paise(profile, side, notional_paise) / nav_paise


def _candidate_weights(utilities: dict[str, float]) -> dict[str, float]:
    """Utility-proportional allocation among positive-utility names, capped
    per name at NAME_CAP, leaving at least CASH_FLOOR uninvested. Clipped
    names are not re-normalized -- any weight a cap removes just stays as
    extra cash, which is the more conservative outcome."""
    positive = {k: v for k, v in utilities.items() if v > 0}
    if not positive:
        return {}
    total_allocable = 1.0 - CASH_FLOOR
    utility_sum = sum(positive.values())
    return {
        instrument_id: min(utility * total_allocable / utility_sum, NAME_CAP)
        for instrument_id, utility in positive.items()
    }


def build_decision_policy(
    forecasts: pl.DataFrame,
    labels: dict[tuple[str, date], float],
    all_sessions: Sequence[date],
    *,
    hurdle_mode: HurdleMode = "adaptive",
    cost_profile: CostProfile | None = None,
    calibration_window: int = DEFAULT_TRAILING_WINDOW,
) -> PolicyFn:
    forecast_by_key = {
        (row["instrument_id"], row["decision_session"]): row
        for row in forecasts.iter_rows(named=True)
        if row["model_version"] != FALLBACK_MODEL_VERSION
    }
    tracker = CalibrationTracker(window=calibration_window)
    session_index = {s: i for i, s in enumerate(all_sessions)}
    state = {"matured_up_to_idx": -1}

    def policy(ctx: DecisionContext) -> dict[str, float]:
        if hurdle_mode == "adaptive":
            current_idx = session_index.get(ctx.decision_session)
            if current_idx is not None:
                for idx in range(state["matured_up_to_idx"] + 1, current_idx + 1):
                    session = all_sessions[idx]
                    for instrument_id in ctx.universe:
                        forecast_row = forecast_by_key.get((instrument_id, session))
                        label = labels.get((instrument_id, session))
                        if forecast_row is not None and label is not None:
                            tracker.record(forecast_row["q50"], label)
                state["matured_up_to_idx"] = current_idx
            hurdle_result: HurdleResult | None = compute_adaptive_hurdle(
                tracker.trailing_error()
            )
        elif hurdle_mode == "fixed":
            hurdle_result = HurdleResult(
                hurdle=FIXED_HURDLE_FLOOR, fallback_tag="fixed_hurdle_mode"
            )
        else:
            hurdle_result = None  # always_act: no gate, so no hurdle is computed

        profile = cost_profile or find_profile(ctx.decision_session)

        utilities: dict[str, float] = {}
        for instrument_id in ctx.universe:
            forecast_row = forecast_by_key.get((instrument_id, ctx.decision_session))
            if forecast_row is not None:
                utilities[instrument_id] = forecast_utility(
                    forecast_row["q10"], forecast_row["q50"], forecast_row["q90"]
                )
        candidate_weights = _candidate_weights(utilities)

        target_weights: dict[str, float] = {}
        considered = set(ctx.universe) & (set(utilities) | set(ctx.positions))
        for instrument_id in considered:
            prior_weight = _prior_weight(ctx, instrument_id)
            if instrument_id not in utilities:
                # No usable forecast this session -- no new information to
                # act on, so don't force an exit; hold whatever's there.
                target_weights[instrument_id] = prior_weight
                continue
            candidate_weight = candidate_weights.get(instrument_id, 0.0)

            if hurdle_mode == "always_act":
                # Run C: same forecasts, fixed weekly rebalancing -- no
                # gain-vs-hurdle gate at all.
                target_weights[instrument_id] = candidate_weight
                continue

            weight_delta = candidate_weight - prior_weight
            gain = weight_delta * utilities[instrument_id] - _cost_fraction(
                weight_delta, profile, ctx.nav_paise
            )
            assert hurdle_result is not None
            action, _reason = decide_action(gain, hurdle_result, candidate_feasible=True)
            target_weights[instrument_id] = candidate_weight if action == "ACT" else prior_weight

        return target_weights

    return policy
