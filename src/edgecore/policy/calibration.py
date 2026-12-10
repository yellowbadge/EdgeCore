"""Trailing out-of-sample forecast-error tracking that feeds EC-04's
adaptive hurdle (blueprint §04). A residual is only valid to record once
its forecast's label has matured -- this module trusts the caller on that;
the walk-forward decision loop is where "matured by this cutoff" is
actually enforced (same pattern as lgbm_forecast.build_labels).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from edgecore.policy.hurdle import trailing_oos_forecast_error

DEFAULT_TRAILING_WINDOW = 60


@dataclass
class CalibrationTracker:
    window: int = DEFAULT_TRAILING_WINDOW
    _residuals: list[float] = field(default_factory=list)

    def record(self, forecast_q50: float, realized_return: float) -> None:
        self._residuals.append(forecast_q50 - realized_return)

    def trailing_error(self) -> float | None:
        return trailing_oos_forecast_error(self._residuals[-self.window :])
