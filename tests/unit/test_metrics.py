from __future__ import annotations

import math
import statistics
from datetime import date

import polars as pl
import pytest

from edgecore.data.contracts import PORTFOLIO_DAILY_SCHEMA
from edgecore.reports.metrics import (
    cost_drag_summary,
    daily_net_returns,
    max_drawdown_summary,
    net_sharpe,
    one_way_turnover_summary,
)


def _portfolio_daily(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=PORTFOLIO_DAILY_SCHEMA)


def test_daily_net_returns_matches_hand_calculation() -> None:
    rows = [
        {
            "run_id": "r", "session": date(2024, 1, i + 1), "gross_nav": nav,
            "net_nav": nav, "cash": 0.0, "turnover": 0.0, "cost_drag": 0.0,
            "drawdown": 0.0, "stale_marks": False,
        }
        for i, nav in enumerate([100.0, 110.0, 99.0])
    ]
    returns = daily_net_returns(_portfolio_daily(rows))
    assert returns == pytest.approx([0.10, 99.0 / 110.0 - 1])


def test_net_sharpe_none_with_fewer_than_two_returns() -> None:
    assert net_sharpe([]) is None
    assert net_sharpe([0.01]) is None


def test_net_sharpe_none_with_zero_variance() -> None:
    assert net_sharpe([0.001, 0.001, 0.001]) is None


def test_net_sharpe_matches_hand_calculation() -> None:
    returns = [0.01, -0.005, 0.02, 0.0, -0.01]
    expected = (statistics.fmean(returns) / statistics.pstdev(returns)) * math.sqrt(252)
    assert net_sharpe(returns) == expected


def test_one_way_turnover_summary_is_mean_of_field() -> None:
    rows = [
        {
            "run_id": "r", "session": date(2024, 1, i + 1), "gross_nav": 100.0,
            "net_nav": 100.0, "cash": 0.0, "turnover": t, "cost_drag": 0.0,
            "drawdown": 0.0, "stale_marks": False,
        }
        for i, t in enumerate([0.1, 0.2, 0.3])
    ]
    assert one_way_turnover_summary(_portfolio_daily(rows)) == pytest.approx(0.2)


def test_max_drawdown_summary_is_worst_value() -> None:
    rows = [
        {
            "run_id": "r", "session": date(2024, 1, i + 1), "gross_nav": 100.0,
            "net_nav": 100.0, "cash": 0.0, "turnover": 0.0, "cost_drag": 0.0,
            "drawdown": d, "stale_marks": False,
        }
        for i, d in enumerate([0.0, 0.05, 0.12, 0.03])
    ]
    assert max_drawdown_summary(_portfolio_daily(rows)) == 0.12


def test_cost_drag_summary_is_cumulative() -> None:
    rows = [
        {
            "run_id": "r", "session": date(2024, 1, i + 1), "gross_nav": 100.0,
            "net_nav": 100.0, "cash": 0.0, "turnover": 0.0, "cost_drag": c,
            "drawdown": 0.0, "stale_marks": False,
        }
        for i, c in enumerate([0.001, 0.002, 0.0015])
    ]
    assert cost_drag_summary(_portfolio_daily(rows)) == pytest.approx(0.0045)
