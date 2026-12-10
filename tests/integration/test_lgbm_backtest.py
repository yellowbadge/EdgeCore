"""End-to-end: the real LightGBM forecaster driving a full backtest through
the Run B scaffold (blueprint benchmark Run B, "plain LightGBM ranking plus
fixed top-K")."""

from __future__ import annotations

from edgecore.data.fixtures import generate_synthetic_bundle
from edgecore.models.lgbm_forecast import ForecastScoreModel, walk_forward_forecasts
from edgecore.models.topk_lgbm import build_topk_policy
from edgecore.simulate.engine import run_backtest


def test_forecast_score_model_runs_end_to_end_through_the_engine() -> None:
    bundle = generate_synthetic_bundle(seed=321, n_instruments=8)
    universe = [inst.instrument_id for inst in bundle.universe]

    forecasts = walk_forward_forecasts(
        run_id="lgbm-e2e",
        bars=bundle.bars,
        all_sessions=bundle.sessions,
        decision_sessions=bundle.sessions,
        universe=universe,
        min_training_rows=10,
    )
    score_model = ForecastScoreModel(forecasts)
    policy = build_topk_policy(score_model, k=3)

    ledger, portfolio_daily = run_backtest(
        run_id="lgbm-e2e",
        bars=bundle.bars,
        sessions=bundle.sessions,
        policy_fn=policy,
        starting_cash_paise=10_000_000_000,
        universe=universe,
    )

    assert portfolio_daily.height == len(bundle.sessions)
    assert ledger.cash_paise() >= 0
    assert all(shares >= 0 for shares in ledger.positions().values())
    assert len(ledger.positions()) <= 3
