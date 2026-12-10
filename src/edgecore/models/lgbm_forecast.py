"""Walk-forward LightGBM quantile forecaster (blueprint §06 Week 3 ML-01).

Produces q10/q50/q90 forward-return forecasts per instrument per decision
session (FORECASTS_SCHEMA). Fit is walk-forward: a training label for
decision_session D only exists once D + horizon_sessions has itself
matured, so the model fit for a given decision_session never trains on
a label that depends on data from after that session's cutoff.

No sector taxonomy exists in this dataset yet (blueprint §05's
`sector_baseline` presumes one) -- `sector_baseline` here is the
cross-sectional median q50 forecast across the universe at that decision
session, a documented placeholder, not a claim about sector membership.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import lightgbm as lgb
import numpy as np
import polars as pl

from edgecore.data.contracts import FORECASTS_SCHEMA
from edgecore.features.builder import build_features
from edgecore.simulate.engine import DecisionContext

FEATURE_NAMES = (
    "ret_5s", "ret_20s", "ret_60s", "volatility_20s",
    "volume_adv_ratio", "drawdown_60s", "peer_relative_momentum",
)
QUANTILES = {"q10": 0.1, "q50": 0.5, "q90": 0.9}
MODEL_VERSION = "lgbm-quantile-v1"
FALLBACK_MODEL_VERSION = "fallback_insufficient_history"
MIN_TRAINING_ROWS = 50
DEFAULT_HORIZON_SESSIONS = 5


def build_labels(
    bars: pl.DataFrame,
    all_sessions: Sequence[date],
    decision_sessions: Sequence[date],
    universe: Sequence[str],
    horizon_sessions: int,
) -> dict[tuple[str, date], float]:
    """Forward adjusted-close return from each decision_session to the
    session horizon_sessions later in the full daily calendar. Only
    computable once that later session exists in `all_sessions` -- callers
    walking forward must not look up a label for a decision_session whose
    horizon hasn't matured yet."""
    session_index = {s: i for i, s in enumerate(all_sessions)}
    close_lookup: dict[tuple[str, date], float] = {
        (row["instrument_id"], row["session"]): row["adjusted_close"]
        for row in bars.select("instrument_id", "session", "adjusted_close").iter_rows(named=True)
        if row["adjusted_close"] is not None
    }

    labels: dict[tuple[str, date], float] = {}
    for decision_session in decision_sessions:
        start_idx = session_index.get(decision_session)
        if start_idx is None:
            continue
        target_idx = start_idx + horizon_sessions
        if target_idx >= len(all_sessions):
            continue
        target_session = all_sessions[target_idx]
        for instrument_id in universe:
            start_price = close_lookup.get((instrument_id, decision_session))
            end_price = close_lookup.get((instrument_id, target_session))
            if not start_price or end_price is None:
                continue
            labels[(instrument_id, decision_session)] = end_price / start_price - 1.0
    return labels


def _feature_vector(features_row: dict[str, float | None]) -> list[float] | None:
    values = [features_row[name] for name in FEATURE_NAMES]
    if any(v is None for v in values):
        return None
    return [float(v) for v in values]  # type: ignore[arg-type]


def _fallback_forecast_row(
    run_id: str, instrument_id: str, decision_session: date, horizon_sessions: int
) -> dict[str, object]:
    return {
        "run_id": run_id,
        "instrument_id": instrument_id,
        "decision_session": decision_session,
        "horizon_sessions": horizon_sessions,
        "q10": 0.0,
        "q50": 0.0,
        "q90": 0.0,
        "sector_baseline": 0.0,
        "model_version": FALLBACK_MODEL_VERSION,
    }


def walk_forward_forecasts(
    run_id: str,
    bars: pl.DataFrame,
    all_sessions: Sequence[date],
    decision_sessions: Sequence[date],
    universe: Sequence[str],
    horizon_sessions: int = DEFAULT_HORIZON_SESSIONS,
    min_training_rows: int = MIN_TRAINING_ROWS,
) -> pl.DataFrame:
    decision_sessions = sorted(decision_sessions)
    labels = build_labels(bars, all_sessions, decision_sessions, universe, horizon_sessions)

    all_features = build_features(bars, decision_sessions, universe)
    features_by_key: dict[tuple[str, date], dict[str, float | None]] = {
        (row["instrument_id"], row["decision_session"]): row["features"]
        for row in all_features.iter_rows(named=True)
    }

    rows: list[dict[str, object]] = []
    for decision_session in decision_sessions:
        # Training set: every (instrument, past decision_session) pair whose
        # label has already matured strictly before this decision_session's
        # own cutoff -- i.e. its target session is at or before this one.
        train_x: list[list[float]] = []
        train_y: list[float] = []
        for (instrument_id, label_session), label_value in labels.items():
            if label_session >= decision_session:
                continue
            feature_row = features_by_key.get((instrument_id, label_session))
            if feature_row is None:
                continue
            vector = _feature_vector(feature_row)
            if vector is None:
                continue
            train_x.append(vector)
            train_y.append(label_value)

        predictions: dict[str, dict[str, float]] = {}
        if len(train_x) >= min_training_rows:
            train_set = lgb.Dataset(
                np.array(train_x), label=np.array(train_y), feature_name=list(FEATURE_NAMES)
            )
            quantile_boosters = {
                name: lgb.train(
                    {
                        "objective": "quantile", "alpha": alpha,
                        "num_leaves": 7, "min_data_in_leaf": 5, "verbosity": -1,
                    },
                    train_set,
                    num_boost_round=50,
                )
                for name, alpha in QUANTILES.items()
            }
            for instrument_id in universe:
                feature_row = features_by_key.get((instrument_id, decision_session))
                if feature_row is None:
                    continue
                vector = _feature_vector(feature_row)
                if vector is None:
                    continue
                raw = {
                    name: float(booster.predict(np.array([vector]))[0])
                    for name, booster in quantile_boosters.items()
                }
                # Independently-fit quantile models can cross (e.g. q10 >
                # q50); sort so downstream consumers can rely on q10 <=
                # q50 <= q90 without re-checking it themselves.
                q10, q50, q90 = sorted((raw["q10"], raw["q50"], raw["q90"]))
                predictions[instrument_id] = {"q10": q10, "q50": q50, "q90": q90}

        if predictions:
            sector_baseline = sorted(p["q50"] for p in predictions.values())[len(predictions) // 2]
            for instrument_id, quantiles in predictions.items():
                rows.append({
                    "run_id": run_id,
                    "instrument_id": instrument_id,
                    "decision_session": decision_session,
                    "horizon_sessions": horizon_sessions,
                    "q10": quantiles["q10"],
                    "q50": quantiles["q50"],
                    "q90": quantiles["q90"],
                    "sector_baseline": sector_baseline,
                    "model_version": MODEL_VERSION,
                })
        else:
            for instrument_id in universe:
                if (instrument_id, decision_session) in features_by_key:
                    rows.append(_fallback_forecast_row(
                        run_id, instrument_id, decision_session, horizon_sessions
                    ))

    if not rows:
        return pl.DataFrame(schema=FORECASTS_SCHEMA)
    return pl.DataFrame(rows, schema=FORECASTS_SCHEMA)


class ForecastScoreModel:
    """Adapts a precomputed walk-forward forecast table to the Run B
    ScoreModel protocol (models.topk_lgbm) -- the forecaster is fit over the
    whole run up front (it needs to see the full `all_sessions` calendar to
    index horizons), then this wraps simple point lookups per decision."""

    def __init__(self, forecasts: pl.DataFrame) -> None:
        self._q50_by_key: dict[tuple[str, date], float] = {
            (row["instrument_id"], row["decision_session"]): row["q50"]
            for row in forecasts.iter_rows(named=True)
            if row["model_version"] != FALLBACK_MODEL_VERSION
        }

    def score(self, ctx: DecisionContext, instrument_id: str) -> float | None:
        return self._q50_by_key.get((instrument_id, ctx.decision_session))
