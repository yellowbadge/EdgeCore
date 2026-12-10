"""Tests for the plumbing around the adaptive hurdle (EC-04).

The adaptive formula itself is a TODO(human) in policy/hurdle.py; these
tests cover the warm-up/stale fallback and decide_action dispatch, which are
already fully implemented and shouldn't regress while that's filled in.
"""

from __future__ import annotations

import pytest

from edgecore.policy.hurdle import (
    ADAPTIVE_CLIP_MAX,
    ADAPTIVE_CLIP_MIN,
    ADAPTIVE_MULTIPLIER,
    FIXED_HURDLE_FLOOR,
    compute_adaptive_hurdle,
    decide_action,
    trailing_oos_forecast_error,
)


def test_trailing_error_none_with_insufficient_history() -> None:
    assert trailing_oos_forecast_error([0.01] * 5) is None


def test_trailing_error_rmse_of_sufficient_history() -> None:
    residuals = [0.01] * 20
    err = trailing_oos_forecast_error(residuals)
    assert err == pytest.approx(0.01)


def test_warmup_falls_back_to_fixed_floor() -> None:
    result = compute_adaptive_hurdle(trailing_oos_error=None)
    assert result.hurdle == FIXED_HURDLE_FLOOR
    assert result.fallback_tag == "fixed_floor_warmup"


def test_stale_or_infeasible_inputs_force_fixed_floor() -> None:
    result = compute_adaptive_hurdle(
        trailing_oos_error=0.02, inputs_stale_or_infeasible=True
    )
    assert result.hurdle == FIXED_HURDLE_FLOOR
    assert result.fallback_tag == "fixed_floor_stale_inputs"


def test_decide_action_blocks_infeasible_candidate() -> None:
    action, reason = decide_action(
        gain=1.0,
        hurdle_result=compute_adaptive_hurdle(trailing_oos_error=None),
        candidate_feasible=False,
    )
    assert action == "BLOCKED"


def test_decide_action_holds_when_gain_below_hurdle() -> None:
    hurdle_result = compute_adaptive_hurdle(trailing_oos_error=None)
    action, reason = decide_action(
        gain=hurdle_result.hurdle / 2,
        hurdle_result=hurdle_result,
        candidate_feasible=True,
    )
    assert action == "HOLD"
    assert "gain_below_hurdle" in reason


def test_decide_action_acts_when_gain_exceeds_hurdle() -> None:
    hurdle_result = compute_adaptive_hurdle(trailing_oos_error=None)
    action, reason = decide_action(
        gain=hurdle_result.hurdle * 2,
        hurdle_result=hurdle_result,
        candidate_feasible=True,
    )
    assert action == "ACT"
    assert "gain_exceeds_hurdle" in reason


def test_adaptive_hurdle_mid_range() -> None:
    # trailing_oos_error * multiplier lands inside [clip_min, clip_max]
    trailing_error = 0.004
    result = compute_adaptive_hurdle(trailing_oos_error=trailing_error)
    assert result.fallback_tag == "adaptive"
    expected = FIXED_HURDLE_FLOOR + ADAPTIVE_MULTIPLIER * trailing_error
    assert result.hurdle == pytest.approx(expected)
    assert ADAPTIVE_CLIP_MIN < expected - FIXED_HURDLE_FLOOR < ADAPTIVE_CLIP_MAX


def test_adaptive_hurdle_clips_to_floor_when_error_tiny() -> None:
    result = compute_adaptive_hurdle(trailing_oos_error=1e-6)
    assert result.fallback_tag == "adaptive"
    assert result.hurdle == pytest.approx(FIXED_HURDLE_FLOOR + ADAPTIVE_CLIP_MIN)


def test_adaptive_hurdle_clips_to_ceiling_when_error_huge() -> None:
    result = compute_adaptive_hurdle(trailing_oos_error=1.0)
    assert result.fallback_tag == "adaptive"
    assert result.hurdle == pytest.approx(FIXED_HURDLE_FLOOR + ADAPTIVE_CLIP_MAX)
