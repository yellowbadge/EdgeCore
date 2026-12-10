"""Point-in-time feature builder (blueprint §05 features contract).

Every feature for a given (instrument, decision_session) is computed only
from bars with known_at <= that session's post-close cutoff -- "absent time
metadata is not treated as known then" (§02). A row is emitted only when
there is at least one matured bar for that instrument; there's nothing
honest to compute otherwise.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime

import polars as pl

from edgecore.data.contracts import FEATURES_SCHEMA
from edgecore.data.time_contract import POST_CLOSE_CUTOFF_TIME

FEATURE_SCHEMA_VERSION = "v1"


@dataclass(frozen=True, slots=True)
class _MaturedBar:
    session: date
    close: float
    volume: int
    known_at: datetime


def _matured_history(inst_bars: pl.DataFrame, cutoff_at: datetime) -> list[_MaturedBar]:
    """Rows known by cutoff_at, sorted by session -- not by known_at, since a
    delayed record's session can still precede later-dated, earlier-known
    rows in the raw table."""
    # adjusted_close, not raw_close: momentum/volatility/drawdown must not see
    # a split as a fake price move (§05 "adjusted_* are total-return-adjusted
    # for research use").
    matured = inst_bars.filter(pl.col("known_at") <= cutoff_at).sort("session")
    return [
        _MaturedBar(session=row["session"], close=row["adjusted_close"], volume=row["volume"],
                    known_at=row["known_at"])
        for row in matured.iter_rows(named=True)
        if row["adjusted_close"] is not None
    ]


def _trailing_return(history: list[_MaturedBar], lookback: int) -> float | None:
    if len(history) <= lookback or history[-1 - lookback].close == 0:
        return None
    return (history[-1].close / history[-1 - lookback].close) - 1.0


def _volatility(history: list[_MaturedBar], window: int) -> float | None:
    if len(history) <= window:
        return None
    closes = [bar.close for bar in history[-(window + 1):]]
    daily_returns = [
        closes[i] / closes[i - 1] - 1.0 for i in range(1, len(closes)) if closes[i - 1] != 0
    ]
    if len(daily_returns) < 2:
        return None
    return statistics.pstdev(daily_returns)


def _volume_adv_ratio(history: list[_MaturedBar], window: int) -> float | None:
    if len(history) <= window:
        return None
    trailing = history[-(window + 1):-1]
    adv = sum(bar.volume for bar in trailing) / len(trailing)
    if adv == 0:
        return None
    return history[-1].volume / adv


def _drawdown(history: list[_MaturedBar], window: int) -> float | None:
    if len(history) < window:
        return None
    windowed = history[-window:]
    peak = max(bar.close for bar in windowed)
    if peak == 0:
        return None
    return (windowed[-1].close / peak) - 1.0


def build_features(
    bars: pl.DataFrame, decision_sessions: Sequence[date], universe: Sequence[str]
) -> pl.DataFrame:
    rows: list[dict[str, object]] = []

    for decision_session in decision_sessions:
        cutoff_at = datetime.combine(decision_session, POST_CLOSE_CUTOFF_TIME)
        per_instrument_history: dict[str, list[_MaturedBar]] = {}
        per_instrument_ret20: dict[str, float] = {}

        for instrument_id in universe:
            inst_bars = bars.filter(pl.col("instrument_id") == instrument_id)
            history = _matured_history(inst_bars, cutoff_at)
            per_instrument_history[instrument_id] = history
            ret20 = _trailing_return(history, 20)
            if ret20 is not None:
                per_instrument_ret20[instrument_id] = ret20

        peer_median = (
            statistics.median(per_instrument_ret20.values()) if per_instrument_ret20 else None
        )

        for instrument_id in universe:
            history = per_instrument_history[instrument_id]
            if not history:
                continue
            ret20 = per_instrument_ret20.get(instrument_id)
            peer_relative = (
                ret20 - peer_median if ret20 is not None and peer_median is not None else None
            )
            rows.append({
                "instrument_id": instrument_id,
                "decision_session": decision_session,
                "max_source_known_at": max(bar.known_at for bar in history),
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "features": {
                    "ret_5s": _trailing_return(history, 5),
                    "ret_20s": ret20,
                    "ret_60s": _trailing_return(history, 60),
                    "volatility_20s": _volatility(history, 20),
                    "volume_adv_ratio": _volume_adv_ratio(history, 20),
                    "drawdown_60s": _drawdown(history, 60),
                    "peer_relative_momentum": peer_relative,
                },
            })

    if not rows:
        return pl.DataFrame(schema=FEATURES_SCHEMA)
    return pl.DataFrame(rows, schema=FEATURES_SCHEMA)
