"""End-to-end: the real walk-forward forecaster feeding the EC-04 decision
policy through a full backtest -- the arm the whole benchmark exists to
evaluate (blueprint benchmark Run F vs Runs A/B)."""

from __future__ import annotations

from edgecore.data.fixtures import generate_synthetic_bundle
from edgecore.models.lgbm_forecast import build_labels, walk_forward_forecasts
from edgecore.policy.decide import build_decision_policy
from edgecore.simulate.engine import run_backtest


def test_decision_policy_runs_end_to_end_without_error() -> None:
    bundle = generate_synthetic_bundle(seed=77, n_instruments=8)
    universe = [inst.instrument_id for inst in bundle.universe]

    forecasts = walk_forward_forecasts(
        run_id="decision-e2e",
        bars=bundle.bars,
        all_sessions=bundle.sessions,
        decision_sessions=bundle.sessions,
        universe=universe,
        min_training_rows=10,
    )
    labels = build_labels(
        bundle.bars, bundle.sessions, bundle.sessions, universe, horizon_sessions=5
    )
    policy = build_decision_policy(forecasts, labels, bundle.sessions)

    ledger, portfolio_daily = run_backtest(
        run_id="decision-e2e",
        bars=bundle.bars,
        sessions=bundle.sessions,
        policy_fn=policy,
        starting_cash_paise=10_000_000_000,
        universe=universe,
    )

    assert portfolio_daily.height == len(bundle.sessions)
    assert ledger.cash_paise() >= 0
    assert all(shares >= 0 for shares in ledger.positions().values())


def test_decision_policy_is_deterministic() -> None:
    bundle = generate_synthetic_bundle(seed=77, n_instruments=8)
    universe = [inst.instrument_id for inst in bundle.universe]

    def run() -> object:
        forecasts = walk_forward_forecasts(
            run_id="decision-e2e-2",
            bars=bundle.bars,
            all_sessions=bundle.sessions,
            decision_sessions=bundle.sessions,
            universe=universe,
            min_training_rows=10,
        )
        labels = build_labels(
            bundle.bars, bundle.sessions, bundle.sessions, universe, horizon_sessions=5
        )
        policy = build_decision_policy(forecasts, labels, bundle.sessions)
        return run_backtest(
            run_id="decision-e2e-2",
            bars=bundle.bars,
            sessions=bundle.sessions,
            policy_fn=policy,
            starting_cash_paise=10_000_000_000,
            universe=universe,
        )[1]

    assert run().equals(run())
