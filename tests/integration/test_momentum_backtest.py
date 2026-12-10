"""End-to-end: the momentum baseline policy driving a full backtest over the
synthetic fixture (blueprint benchmark Run A, "momentum reference")."""

from __future__ import annotations

from edgecore.data.fixtures import generate_synthetic_bundle
from edgecore.models.momentum import build_momentum_policy
from edgecore.simulate.engine import run_backtest


def test_momentum_policy_runs_end_to_end_without_error() -> None:
    bundle = generate_synthetic_bundle(seed=123, n_instruments=8)
    universe = [inst.instrument_id for inst in bundle.universe]
    policy = build_momentum_policy(k=3)

    ledger, portfolio_daily = run_backtest(
        run_id="momentum-e2e",
        bars=bundle.bars,
        sessions=bundle.sessions,
        policy_fn=policy,
        starting_cash_paise=10_000_000_000,
        universe=universe,
    )

    assert portfolio_daily.height == len(bundle.sessions)
    assert ledger.cash_paise() >= 0
    assert all(shares >= 0 for shares in ledger.positions().values())
    # Long-only, top-3-of-8: never more names held at once than k allows for
    # (a prior week's names can still be winding down via sells, so this
    # checks the *target* discipline indirectly via final holdings count).
    assert len(ledger.positions()) <= 3


def test_momentum_policy_is_deterministic() -> None:
    bundle = generate_synthetic_bundle(seed=123, n_instruments=8)
    universe = [inst.instrument_id for inst in bundle.universe]

    first = run_backtest(
        run_id="momentum-e2e",
        bars=bundle.bars,
        sessions=bundle.sessions,
        policy_fn=build_momentum_policy(k=3),
        starting_cash_paise=10_000_000_000,
        universe=universe,
    )[1]
    second = run_backtest(
        run_id="momentum-e2e",
        bars=bundle.bars,
        sessions=bundle.sessions,
        policy_fn=build_momentum_policy(k=3),
        starting_cash_paise=10_000_000_000,
        universe=universe,
    )[1]
    assert first.equals(second)
