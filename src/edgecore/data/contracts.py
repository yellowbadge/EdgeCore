"""Parquet schema contracts (blueprint §05 "Parquet contracts").

These are the on-disk schemas for the large immutable artifacts that SQLite
only references by path + sha256. Defined with Polars dtypes so the
validation layer and the feature/label builder share one source of truth.

Point-in-time discipline: every table that feeds a decision carries a
`known_at` (or `max_source_known_at`) column. A record is usable for a
decision cutoff only if `known_at <= cutoff`; "absent time metadata is not
treated as known then" (§02 Data and time contract) — callers must reject
rows missing it rather than defaulting them to "known".
"""

from __future__ import annotations

import polars as pl

# Mixed-dtype schema dicts (some fields given as bare classes like pl.Utf8,
# others as instances like pl.List(pl.Utf8)) need this explicit annotation,
# or mypy widens the literal to dict[str, object] and pl.Schema() rejects it.
_Field = pl.DataType | type[pl.DataType]

# bars: unique on (snapshot_id, instrument_id, session) for the normalized
# version. raw_* columns preserve the source OHLCV; adjusted_* are
# total-return-adjusted for research use. `flags` carries e.g. suspended /
# halted / missing-open markers.
_BARS_FIELDS: dict[str, _Field] = {
    "snapshot_id": pl.Utf8,
    "instrument_id": pl.Utf8,
    "session": pl.Date,
    "known_at": pl.Datetime("us", time_zone="UTC"),
    "raw_open": pl.Float64,
    "raw_high": pl.Float64,
    "raw_low": pl.Float64,
    "raw_close": pl.Float64,
    "adjusted_close": pl.Float64,
    "volume": pl.Int64,
    "flags": pl.List(pl.Utf8),
}
BARS_SCHEMA = pl.Schema(_BARS_FIELDS)

# actions: corporate actions / universe membership. Raw source lineage is
# kept in the dataset manifest, never joined if known_at is later than the
# decision cutoff it would otherwise feed.
_ACTIONS_FIELDS: dict[str, _Field] = {
    "snapshot_id": pl.Utf8,
    "instrument_id": pl.Utf8,
    "action_id": pl.Utf8,
    "action_type": pl.Utf8,  # split | dividend | bonus | universe_add | universe_remove
    "announcement_known_at": pl.Datetime("us", time_zone="UTC"),
    "effective_date": pl.Date,
    "payment_date": pl.Date,
    "amount_or_ratio": pl.Float64,
}
ACTIONS_SCHEMA = pl.Schema(_ACTIONS_FIELDS)

# features: built only from records known at the configured post-close
# cutoff. max_source_known_at is the latest known_at among inputs used, so
# downstream code can audit staleness without re-deriving it.
_FEATURES_FIELDS: dict[str, _Field] = {
    "instrument_id": pl.Utf8,
    "decision_session": pl.Date,
    "max_source_known_at": pl.Datetime("us", time_zone="UTC"),
    "feature_schema_version": pl.Utf8,
    "features": pl.Struct({
        "ret_5s": pl.Float64,
        "ret_20s": pl.Float64,
        "ret_60s": pl.Float64,
        "volatility_20s": pl.Float64,
        "volume_adv_ratio": pl.Float64,
        "drawdown_60s": pl.Float64,
        "peer_relative_momentum": pl.Float64,
    }),
}
FEATURES_SCHEMA = pl.Schema(_FEATURES_FIELDS)

# forecasts: q10/q50/q90 quantile outputs per instrument per decision session,
# tagged with the run that produced them and the sector baseline used.
_FORECASTS_FIELDS: dict[str, _Field] = {
    "run_id": pl.Utf8,
    "instrument_id": pl.Utf8,
    "decision_session": pl.Date,
    "horizon_sessions": pl.Int32,
    "q10": pl.Float64,
    "q50": pl.Float64,
    "q90": pl.Float64,
    "sector_baseline": pl.Float64,
    "model_version": pl.Utf8,
}
FORECASTS_SCHEMA = pl.Schema(_FORECASTS_FIELDS)

# decisions: one row per (run, instrument, decision_session). `trace`
# captures the full explain-a-decision reasoning (blueprint §04 decision
# inspector): hurdle used, binding constraints, forecast range, cost.
_DECISIONS_FIELDS: dict[str, _Field] = {
    "run_id": pl.Utf8,
    "paper_session_id": pl.Utf8,  # nullable: set only when emitted from a paper run
    "instrument_id": pl.Utf8,
    "decision_session": pl.Date,
    "action": pl.Utf8,  # BUY | REDUCE | EXIT | HOLD | BLOCKED
    "prior_weight": pl.Float64,
    "target_weight": pl.Float64,
    "expected_return_low": pl.Float64,
    "expected_return_high": pl.Float64,
    "estimated_cost": pl.Float64,
    "hurdle": pl.Float64,
    "reason_code": pl.Utf8,
    "binding_constraints": pl.List(pl.Utf8),
    "trace_ref": pl.Utf8,  # pointer into the run's full trace artifact
}
DECISIONS_SCHEMA = pl.Schema(_DECISIONS_FIELDS)

# portfolio_daily: one row per (run, session). Primary logical key is
# run_id + session; duplicates must be rejected before flipping a manifest
# pointer to a new "current" artifact.
_PORTFOLIO_DAILY_FIELDS: dict[str, _Field] = {
    "run_id": pl.Utf8,
    "session": pl.Date,
    "gross_nav": pl.Float64,
    "net_nav": pl.Float64,
    "cash": pl.Float64,
    "turnover": pl.Float64,
    "cost_drag": pl.Float64,
    "drawdown": pl.Float64,
    "stale_marks": pl.Boolean,
}
PORTFOLIO_DAILY_SCHEMA = pl.Schema(_PORTFOLIO_DAILY_FIELDS)


def empty_frame(schema: pl.Schema) -> pl.DataFrame:
    """Build a zero-row frame enforcing a contract's dtypes, for tests and fixtures."""
    return pl.DataFrame(schema=schema)
