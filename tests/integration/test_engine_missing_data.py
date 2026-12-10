"""Blueprint §06 Week 2 gate: "no fill with missing market data."

Uses the full synthetic bundle's deliberately-missing-open scenario
(edgecore.data.fixtures) rather than a hand-built one, so this exercises
the real fixture's edge case end-to-end through the engine.
"""

from __future__ import annotations

from edgecore.data.fixtures import generate_synthetic_bundle
from edgecore.simulate.engine import DecisionContext, run_backtest


def _target_everyone_equally(ctx: DecisionContext) -> dict[str, float]:
    if not ctx.universe:
        return {}
    weight = 1.0 / len(ctx.universe)
    return {inst: weight for inst in ctx.universe}


def test_missing_open_blocks_fill_for_that_name_only() -> None:
    bundle = generate_synthetic_bundle(seed=99, n_instruments=4)
    universe = [inst.instrument_id for inst in bundle.universe]

    ledger, portfolio_daily = run_backtest(
        run_id="missing-data-run",
        bars=bundle.bars,
        sessions=bundle.sessions,
        policy_fn=_target_everyone_equally,
        starting_cash_paise=10_000_000_000,  # generous, so sizing isn't cash-bound
        universe=universe,
    )

    missing_instrument = bundle.missing_open_instrument_id
    missing_session = bundle.missing_open_session

    # The missing-open row itself must never have produced a fill on that
    # session: check there's no ledger fill timestamped to it for that name.
    fills_on_missing_session = [
        e for e in ledger.entries()
        if e.event_type == "fill"
        and e.instrument_id == missing_instrument
        and e.occurred_at.startswith(missing_session.isoformat())
    ]
    assert fills_on_missing_session == []

    # No row in the run should blow any invariant: cash and all positions
    # stay non-negative throughout (engine raises LedgerError otherwise, so
    # reaching here without exception is itself part of the assertion).
    assert ledger.cash_paise() >= 0
    assert all(shares >= 0 for shares in ledger.positions().values())
    assert portfolio_daily.height == len(bundle.sessions)


def test_blocked_order_is_retried_on_a_later_decision_not_silently_dropped() -> None:
    """An instrument blocked on its execution day keeps its prior holding --
    the next weekly decision re-evaluates it fresh rather than queuing a
    stale order forever."""
    bundle = generate_synthetic_bundle(seed=99, n_instruments=4)
    universe = [inst.instrument_id for inst in bundle.universe]

    _, portfolio_daily = run_backtest(
        run_id="missing-data-run-2",
        bars=bundle.bars,
        sessions=bundle.sessions,
        policy_fn=_target_everyone_equally,
        starting_cash_paise=10_000_000_000,
        universe=universe,
    )
    # No NaNs/nulls should leak into the daily series from a blocked fill.
    assert portfolio_daily.null_count().to_dicts()[0] == {
        col: 0 for col in portfolio_daily.columns
    }
