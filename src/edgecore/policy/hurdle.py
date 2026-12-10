"""The adaptive no-trade hurdle — EC-04, the core thesis this project tests.

Blueprint §02 "Forecast, controller and risk":

    Decision rule: let U be expected return proxy less risk penalty over a
    five-session horizon. Gain = U(candidate) - U(current) - estimated
    one-way trade costs. Propose changes only if Gain > adaptive hurdle.
    Hurdle = fixed floor plus a clipped multiple of trailing out-of-sample
    forecast error; define the error and units in portfolio return space
    using only matured observations known at the cutoff. Warm-up: fixed
    floor with explicit fallback tag; if inputs are stale or infeasible,
    block. Tune constants in development only.

This module holds the two pieces with real design freedom: the trailing
out-of-sample error estimate, and the hurdle formula built from it.
"""

from __future__ import annotations

from dataclasses import dataclass

FIXED_HURDLE_FLOOR = 0.0025
"""Fallback hurdle (portfolio-return units) used during warm-up or when the
trailing forecast-error estimate isn't available yet. Tune in development
only -- see DECISIONS.md."""


@dataclass(frozen=True, slots=True)
class HurdleResult:
    hurdle: float
    fallback_tag: str  # "fixed_floor_warmup" | "adaptive" | "fixed_floor_stale_inputs"


def trailing_oos_forecast_error(matured_residuals: list[float]) -> float | None:
    """RMSE of matured, known-at-cutoff forecast residuals (portfolio-return units).

    `matured_residuals` must already be restricted by the caller to
    observations whose actual outcome was knowable at the current decision
    cutoff -- this function does no time-filtering itself. Returns None if
    there isn't enough matured history yet (caller should treat that as
    warm-up).
    """
    if len(matured_residuals) < 20:
        return None
    mean_sq = sum(r * r for r in matured_residuals) / len(matured_residuals)
    return float(mean_sq**0.5)


ADAPTIVE_MULTIPLIER = 1.5
"""Multiple of trailing OOS forecast error added on top of the fixed floor.
Tune in development only -- see DECISIONS.md."""

ADAPTIVE_CLIP_MIN = 0.001
"""Lower bound (portfolio-return units) on the adaptive add-on before it's
added to the fixed floor."""

ADAPTIVE_CLIP_MAX = 0.01
"""Upper bound (portfolio-return units) on the adaptive add-on, so one
volatile forecasting period can't blow the hurdle out indefinitely."""


def compute_adaptive_hurdle(
    trailing_oos_error: float | None,
    *,
    fixed_floor: float = FIXED_HURDLE_FLOOR,
    inputs_stale_or_infeasible: bool = False,
) -> HurdleResult:
    """Combine the fixed floor with a clipped multiple of trailing OOS error.

    hurdle = fixed_floor + clip(ADAPTIVE_MULTIPLIER * trailing_oos_error,
                                 ADAPTIVE_CLIP_MIN, ADAPTIVE_CLIP_MAX)
    """
    if inputs_stale_or_infeasible:
        return HurdleResult(hurdle=fixed_floor, fallback_tag="fixed_floor_stale_inputs")
    if trailing_oos_error is None:
        return HurdleResult(hurdle=fixed_floor, fallback_tag="fixed_floor_warmup")

    add_on = ADAPTIVE_MULTIPLIER * trailing_oos_error
    clipped_add_on = min(max(add_on, ADAPTIVE_CLIP_MIN), ADAPTIVE_CLIP_MAX)
    return HurdleResult(hurdle=fixed_floor + clipped_add_on, fallback_tag="adaptive")


def decide_action(
    gain: float,
    hurdle_result: HurdleResult,
    *,
    candidate_feasible: bool,
) -> tuple[str, str]:
    """Dispatch to BUY/REDUCE/EXIT/HOLD/BLOCKED given a computed gain and hurdle.

    Pure plumbing around compute_adaptive_hurdle -- the actual BUY/REDUCE/EXIT
    split is decided by the controller's target weight sign, not here; this
    function only answers the binary "act vs HOLD vs BLOCKED" question so it
    can be unit-tested independently of the portfolio optimizer.
    """
    if not candidate_feasible:
        return "BLOCKED", "infeasible_candidate"
    if gain > hurdle_result.hurdle:
        return "ACT", f"gain_exceeds_hurdle:{hurdle_result.fallback_tag}"
    return "HOLD", f"gain_below_hurdle:{hurdle_result.fallback_tag}"
