from __future__ import annotations

import pytest

from edgecore.policy.calibration import CalibrationTracker


def test_trailing_error_none_before_twenty_residuals() -> None:
    tracker = CalibrationTracker()
    for i in range(19):
        tracker.record(forecast_q50=0.01, realized_return=0.01 + i * 0.0001)
    assert tracker.trailing_error() is None


def test_trailing_error_matches_hand_calculated_rmse() -> None:
    tracker = CalibrationTracker()
    for _ in range(20):
        tracker.record(forecast_q50=0.05, realized_return=0.0)  # residual = 0.05 each time
    # RMSE of twenty identical 0.05 residuals is 0.05.
    assert tracker.trailing_error() == pytest.approx(0.05)


def test_window_caps_how_much_history_is_kept() -> None:
    tracker = CalibrationTracker(window=20)
    for _ in range(15):
        tracker.record(forecast_q50=0.0, realized_return=0.0)  # residual = 0, 15 of them
    for _ in range(20):
        tracker.record(forecast_q50=0.1, realized_return=0.0)  # residual = 0.1, 20 of them
    # Window=20 keeps only the most recent 20 residuals -- all 0.1s, none of
    # the earlier 0s should still be contributing.
    assert tracker.trailing_error() == pytest.approx(0.1)
