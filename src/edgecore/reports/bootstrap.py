"""Paired block bootstrap for the primary E-vs-D comparison (blueprint §02
Benchmark contract):

    Estimate confidence intervals with paired block bootstrap on aligned
    net portfolio returns ... declare block lengths and stress tests
    before opening holdout.

Why *block* (not i.i.d.) resampling: daily portfolio returns under a
weekly-rebalance, five-session-horizon policy are serially correlated --
a forecast error on Monday still shows up in Tuesday's return. An
ordinary bootstrap that resamples single days independently would
understate that correlation and report a falsely tight interval. Block
bootstrap resamples contiguous chunks of days instead, so within-block
correlation structure survives into the resampled series.

Why *paired*: Run E and Run D share the same forecasts, costs and
universe -- only the hurdle differs. Resampling the day-level *difference*
in returns (not each arm's returns separately) cancels out whatever both
arms have in common from a shared market regime, isolating the effect
of the hurdle itself.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass


def frozen_bootstrap_protocol() -> tuple[int, int]:
    """The founder-declared (block_length, n_resamples) for the primary
    E-vs-D comparison -- blueprint: "declare block lengths and stress
    tests before opening holdout." Frozen here, not passed in at call
    time, so nobody can quietly retune it after seeing holdout results.
    """
    block_length = 5
    """Equal to the forecast horizon (5 sessions) -- long enough to capture
    the serial correlation a 5-session-ahead forecast creates across
    consecutive daily returns."""
    n_resamples = 10_000
    """Common choice for stable percentile tails at the 2.5th/97.5th
    percentile without being slow to run."""
    return block_length, n_resamples


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    mean_diff: float
    ci_lower: float
    ci_upper: float
    block_length: int
    n_resamples: int

    @property
    def positive_lower_bound(self) -> bool:
        """Blueprint research gate: "Require a positive paired block-
        bootstrap lower bound before claiming outperformance." """
        return self.ci_lower > 0


def _resample_once(diffs: Sequence[float], block_length: int, rng: random.Random) -> float:
    """One circular-block resample of `diffs`, back to the original length,
    then its mean. Circular wraparound (via modulo) means every session,
    including ones near the end of the series, has an equal chance of
    starting a block."""
    n = len(diffs)
    resampled: list[float] = []
    while len(resampled) < n:
        start = rng.randrange(n)
        resampled.extend(diffs[(start + i) % n] for i in range(block_length))
    return statistics.fmean(resampled[:n])


def paired_block_bootstrap(
    returns_a: Sequence[float],
    returns_b: Sequence[float],
    *,
    block_length: int,
    n_resamples: int,
    confidence: float = 0.95,
    seed: int | None = None,
) -> BootstrapResult:
    """Confidence interval on mean(returns_a - returns_b) for two aligned
    daily net-portfolio-return series (same sessions, same order -- e.g.
    Run E's and Run D's portfolio_daily net returns over the locked test
    window). A positive ci_lower is the blueprint's bar for claiming
    outperformance (see BootstrapResult.positive_lower_bound)."""
    if len(returns_a) != len(returns_b):
        raise ValueError("returns_a and returns_b must be aligned (same length)")
    if len(returns_a) < block_length:
        raise ValueError("fewer sessions than one block -- can't resample")

    diffs = [a - b for a, b in zip(returns_a, returns_b, strict=True)]
    rng = random.Random(seed)
    resampled_means = sorted(
        _resample_once(diffs, block_length, rng) for _ in range(n_resamples)
    )

    alpha = 1 - confidence
    lower_idx = int((alpha / 2) * n_resamples)
    upper_idx = min(int((1 - alpha / 2) * n_resamples), n_resamples - 1)

    return BootstrapResult(
        mean_diff=statistics.fmean(diffs),
        ci_lower=resampled_means[lower_idx],
        ci_upper=resampled_means[upper_idx],
        block_length=block_length,
        n_resamples=n_resamples,
    )
