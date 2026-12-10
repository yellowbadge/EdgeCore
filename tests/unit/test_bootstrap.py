from __future__ import annotations

import pytest

from edgecore.reports.bootstrap import frozen_bootstrap_protocol, paired_block_bootstrap


def test_frozen_protocol_matches_founder_declared_constants() -> None:
    block_length, n_resamples = frozen_bootstrap_protocol()
    assert block_length == 5
    assert n_resamples == 10_000


def test_identical_arms_give_a_ci_straddling_zero() -> None:
    returns = [0.001, -0.002, 0.003, 0.0, -0.001, 0.002] * 10
    result = paired_block_bootstrap(
        returns, returns, block_length=5, n_resamples=200, seed=7
    )
    assert result.mean_diff == 0.0
    assert result.ci_lower <= 0.0 <= result.ci_upper
    assert not result.positive_lower_bound


def test_strictly_better_arm_gives_a_positive_lower_bound() -> None:
    better = [0.01] * 60
    worse = [0.002] * 60
    result = paired_block_bootstrap(
        better, worse, block_length=5, n_resamples=200, seed=7
    )
    assert result.mean_diff == pytest.approx(0.008)
    assert result.positive_lower_bound


def test_rejects_misaligned_series() -> None:
    with pytest.raises(ValueError):
        paired_block_bootstrap([0.01] * 10, [0.01] * 9, block_length=5, n_resamples=10)


def test_rejects_fewer_sessions_than_one_block() -> None:
    with pytest.raises(ValueError):
        paired_block_bootstrap([0.01] * 3, [0.01] * 3, block_length=5, n_resamples=10)


def test_deterministic_with_a_fixed_seed() -> None:
    returns_a = [0.01, -0.02, 0.015, 0.0, -0.01, 0.02, -0.005] * 5
    returns_b = [0.005, -0.01, 0.01, 0.001, -0.02, 0.015, -0.002] * 5
    first = paired_block_bootstrap(returns_a, returns_b, block_length=5, n_resamples=100, seed=42)
    second = paired_block_bootstrap(returns_a, returns_b, block_length=5, n_resamples=100, seed=42)
    assert first == second
