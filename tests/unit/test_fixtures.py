"""Synthetic fixture generator: determinism and required edge cases.

Blueprint §06 Week 1 gate: "Build synthetic histories covering splits,
holidays, delayed records, missing opens and suspended names... no future
data can pass the cutoff."
"""

from __future__ import annotations

import polars as pl

from edgecore.data.fixtures import SYNTHETIC_HOLIDAYS, generate_synthetic_bundle, trading_sessions


def test_generation_is_deterministic() -> None:
    a = generate_synthetic_bundle(seed=42)
    b = generate_synthetic_bundle(seed=42)
    assert a.bars.equals(b.bars)
    assert a.actions.equals(b.actions)


def test_different_seeds_differ() -> None:
    a = generate_synthetic_bundle(seed=1)
    b = generate_synthetic_bundle(seed=2)
    assert not a.bars.equals(b.bars)


def test_holidays_excluded_from_sessions() -> None:
    sessions = trading_sessions(
        min(SYNTHETIC_HOLIDAYS), max(SYNTHETIC_HOLIDAYS), SYNTHETIC_HOLIDAYS
    )
    assert not (set(sessions) & SYNTHETIC_HOLIDAYS)
    assert all(d.weekday() < 5 for d in sessions)


def test_split_halves_raw_price_but_not_adjusted() -> None:
    bundle = generate_synthetic_bundle()
    rows = bundle.bars.filter(
        pl.col("instrument_id") == bundle.split_instrument_id
    ).sort("session")

    before = rows.filter(pl.col("session") < bundle.split_session)
    after = rows.filter(pl.col("session") >= bundle.split_session)
    assert before.height > 0 and after.height > 0

    # Adjusted close is a continuous return series straddling the split --
    # no single-session jump anywhere close to a 2x factor.
    adj = rows.get_column("adjusted_close").to_list()
    ratios = [adj[i + 1] / adj[i] for i in range(len(adj) - 1)]
    assert all(0.5 < r < 2.0 for r in ratios)

    # Raw close does show the step: the session-over-session ratio at the
    # split boundary is roughly 0.5, unlike ordinary daily moves.
    raw = rows.get_column("raw_close").to_list()
    split_idx = before.height
    boundary_ratio = raw[split_idx] / raw[split_idx - 1]
    assert 0.3 < boundary_ratio < 0.7


def test_missing_open_is_null_and_flagged() -> None:
    bundle = generate_synthetic_bundle()
    row = bundle.bars.filter(
        (pl.col("instrument_id") == bundle.missing_open_instrument_id)
        & (pl.col("session") == bundle.missing_open_session)
    )
    assert row.height == 1
    assert row.get_column("raw_open")[0] is None
    assert "missing_open" in row.get_column("flags")[0]


def test_delayed_record_known_at_is_after_its_own_session() -> None:
    bundle = generate_synthetic_bundle()
    row = bundle.bars.filter(
        (pl.col("instrument_id") == bundle.delayed_instrument_id)
        & (pl.col("session") == bundle.delayed_session)
    )
    assert row.height == 1
    known_at = row.get_column("known_at")[0]
    assert known_at.date() > bundle.delayed_session


def test_no_row_is_known_before_its_own_session() -> None:
    """No-future-data invariant: known_at must never precede the session it describes."""
    bundle = generate_synthetic_bundle()
    violations = bundle.bars.filter(
        pl.col("known_at").dt.date() < pl.col("session")
    )
    assert violations.height == 0


def test_suspended_session_has_zero_volume_and_flag() -> None:
    bundle = generate_synthetic_bundle()
    row = bundle.bars.filter(
        (pl.col("instrument_id") == bundle.suspended_instrument_id)
        & (pl.col("session") == bundle.suspended_session)
    )
    assert row.height == 1
    assert row.get_column("volume")[0] == 0
    assert "suspended" in row.get_column("flags")[0]


def test_bars_null_count_matches_only_known_edge_cases() -> None:
    bundle = generate_synthetic_bundle()
    nulls = bundle.bars.null_count()
    # Only raw_open is null, and only for the one deliberately missing
    # session (an opening-auction print can be absent while the session
    # still traded, so high/low/close/volume stay populated).
    assert nulls.get_column("raw_open")[0] == 1
    for col in (
        "raw_high", "raw_low", "raw_close", "adjusted_close", "volume",
        "instrument_id", "session", "known_at",
    ):
        assert nulls.get_column(col)[0] == 0
