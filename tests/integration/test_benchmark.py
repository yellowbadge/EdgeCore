"""End-to-end: every benchmark arm (A-E plus the two references) run
against identical inputs, with the primary E-vs-D bootstrap comparison
and the headless text report -- blueprint §06 Week 4."""

from __future__ import annotations

from edgecore.data.fixtures import generate_synthetic_bundle
from edgecore.reports.benchmark import run_benchmark
from edgecore.reports.render import render_text_report


def test_run_benchmark_covers_every_arm_and_reference() -> None:
    bundle = generate_synthetic_bundle(seed=4242, n_instruments=8)
    universe = [inst.instrument_id for inst in bundle.universe]

    report = run_benchmark(
        bars=bundle.bars,
        sessions=bundle.sessions,
        universe=universe,
        starting_cash_paise=10_000_000_000,
        top_k=3,
        train_frac=0.4,
        tune_frac=0.3,
        embargo_sessions=5,
    )

    assert set(report.arms) == {
        "A_momentum", "B_topk_lgbm", "C_fixed_rebalance",
        "D_fixed_hurdle", "E_adaptive_hurdle",
        "no_trade_reference", "index_buy_and_hold_reference",
    }
    assert len(report.split.test) > 0
    for arm in report.arms.values():
        assert len(arm.daily_net_returns) == len(report.split.test) - 1

    # No-trade reference started and stayed in cash: flat NAV, zero return.
    assert all(r == 0.0 for r in report.arms["no_trade_reference"].daily_net_returns)

    comparison = report.primary_comparison
    assert comparison.block_length == 5
    assert comparison.n_resamples == 10_000
    assert comparison.ci_lower <= comparison.ci_upper


def test_run_benchmark_rejects_embargo_shorter_than_horizon() -> None:
    bundle = generate_synthetic_bundle(seed=99, n_instruments=6)
    universe = [inst.instrument_id for inst in bundle.universe]
    try:
        run_benchmark(
            bars=bundle.bars,
            sessions=bundle.sessions,
            universe=universe,
            starting_cash_paise=10_000_000_000,
            embargo_sessions=1,
            horizon_sessions=5,
        )
        raise AssertionError("expected ValueError")
    except ValueError:
        pass


def test_render_text_report_mentions_every_arm_and_the_gate() -> None:
    bundle = generate_synthetic_bundle(seed=4242, n_instruments=8)
    universe = [inst.instrument_id for inst in bundle.universe]
    report = run_benchmark(
        bars=bundle.bars,
        sessions=bundle.sessions,
        universe=universe,
        starting_cash_paise=10_000_000_000,
        top_k=3,
    )

    text = render_text_report(report)
    for name in report.arms:
        assert name in text
    assert "Research gate" in text
    assert "E (adaptive hurdle) vs D (fixed hurdle)" in text
