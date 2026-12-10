"""Deterministic synthetic data generator for local development and CI.

Blueprint §06 Week 1 gate: "Build synthetic histories covering splits,
holidays, delayed records, missing opens and suspended names... no future
data can pass the cutoff." Only synthetic fixtures ship by default (§02);
real licensed data is a separate, later decision (see DECISIONS.md).

Everything here is deterministic given `seed` — same seed, same bytes, so a
fixture bundle can be pinned by SHA-256 like any other dataset_asset.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

from edgecore.data.contracts import ACTIONS_SCHEMA, BARS_SCHEMA
from edgecore.data.time_contract import POST_CLOSE_CUTOFF_TIME

# Representative NSE-style holidays for the synthetic calendar window. These
# are illustrative fixture dates, not a real exchange calendar.
SYNTHETIC_HOLIDAYS: frozenset[date] = frozenset(
    {
        date(2024, 1, 26),  # Republic Day
        date(2024, 3, 25),  # Holi
        date(2024, 8, 15),  # Independence Day
        date(2024, 10, 2),  # Gandhi Jayanti
        date(2024, 11, 1),  # Diwali
        date(2025, 1, 26),
        date(2025, 3, 14),
        date(2025, 8, 15),
        date(2025, 10, 2),
        date(2025, 10, 21),
    }
)

def trading_sessions(
    start: date, end: date, holidays: frozenset[date] = SYNTHETIC_HOLIDAYS
) -> list[date]:
    """Weekday sessions in [start, end], excluding holidays."""
    sessions = []
    d = start
    while d <= end:
        if d.weekday() < 5 and d not in holidays:
            sessions.append(d)
        d += timedelta(days=1)
    return sessions


@dataclass(frozen=True, slots=True)
class SyntheticInstrument:
    instrument_id: str
    symbol: str
    exchange: str = "NSE"


def synthetic_universe(n: int) -> list[SyntheticInstrument]:
    return [
        SyntheticInstrument(instrument_id=f"EC-SYN-{i:04d}", symbol=f"SYN{i:04d}")
        for i in range(1, n + 1)
    ]


@dataclass(frozen=True, slots=True)
class FixtureBundle:
    snapshot_id: str
    bars: pl.DataFrame
    actions: pl.DataFrame
    sessions: list[date]
    universe: list[SyntheticInstrument]
    # Edge cases the bundle deliberately contains, keyed by what a test should
    # assert against; populated so tests don't have to re-derive them.
    split_instrument_id: str
    split_session: date
    delayed_instrument_id: str
    delayed_session: date
    missing_open_instrument_id: str
    missing_open_session: date
    suspended_instrument_id: str
    suspended_session: date


def generate_synthetic_bundle(
    seed: int = 20260101,
    n_instruments: int = 12,
    start: date = date(2024, 1, 1),
    end: date = date(2025, 12, 31),
    snapshot_id: str = "synthetic-v1",
) -> FixtureBundle:
    """Generate a deterministic bars/actions bundle covering the required edge cases."""
    rng = random.Random(seed)
    universe = synthetic_universe(n_instruments)
    sessions = trading_sessions(start, end)
    assert len(sessions) >= 30, "need enough sessions for the edge cases to land cleanly"

    # Pick fixed, seed-derived indices for each required edge case so the
    # bundle is reproducible and the edge-case instrument/session pairs are
    # known to tests without re-scanning the frame.
    split_instrument = universe[0]
    split_session = sessions[len(sessions) // 3]
    delayed_instrument = universe[1 % len(universe)]
    delayed_session = sessions[len(sessions) // 2]
    missing_open_instrument = universe[2 % len(universe)]
    missing_open_session = sessions[len(sessions) // 2 + 5]
    suspended_instrument = universe[3 % len(universe)]
    suspended_session = sessions[len(sessions) // 2 + 10]

    bar_rows: list[dict[str, object]] = []
    for inst in universe:
        price = 100.0 + rng.random() * 900.0
        adj_price = price
        split_applied = False
        for session in sessions:
            daily_return = rng.gauss(0.0003, 0.02)
            price *= 1 + daily_return
            adj_price *= 1 + daily_return

            flags: list[str] = []
            raw_open = price * (1 + rng.gauss(0, 0.002))
            raw_high = max(raw_open, price) * (1 + abs(rng.gauss(0, 0.003)))
            raw_low = min(raw_open, price) * (1 - abs(rng.gauss(0, 0.003)))
            raw_close = price
            adjusted_close = adj_price
            volume = int(abs(rng.gauss(500_000, 150_000)))

            # Edge case: 2-for-1 split on split_instrument at split_session.
            # Raw series drops by half going forward; adjusted series stays
            # continuous. This is the case EC-04's "no future data" test
            # keys off: no row before split_session may reflect it.
            if inst.instrument_id == split_instrument.instrument_id and session >= split_session:
                if not split_applied:
                    price /= 2
                    split_applied = True
                raw_open, raw_high, raw_low, raw_close = (
                    v / 2 for v in (raw_open, raw_high, raw_low, raw_close)
                )

            # Edge case: missing open (session has no reliable opening print).
            if (
                inst.instrument_id == missing_open_instrument.instrument_id
                and session == missing_open_session
            ):
                raw_open = None  # type: ignore[assignment]
                flags.append("missing_open")

            # Edge case: suspended trading for one session.
            if (
                inst.instrument_id == suspended_instrument.instrument_id
                and session == suspended_session
            ):
                flags.append("suspended")
                volume = 0

            known_at = datetime.combine(session, POST_CLOSE_CUTOFF_TIME)
            # Edge case: a delayed record — this session's bar for this
            # instrument wasn't knowable until the *next* session's cutoff.
            # Decisions made at `session`'s cutoff must not use it.
            if (
                inst.instrument_id == delayed_instrument.instrument_id
                and session == delayed_session
            ):
                known_at = known_at + timedelta(days=1)
                flags.append("delayed")

            bar_rows.append(
                {
                    "snapshot_id": snapshot_id,
                    "instrument_id": inst.instrument_id,
                    "session": session,
                    "known_at": known_at,
                    "raw_open": raw_open,
                    "raw_high": raw_high,
                    "raw_low": raw_low,
                    "raw_close": raw_close,
                    "adjusted_close": adjusted_close,
                    "volume": volume,
                    "flags": flags,
                }
            )

    bars = pl.DataFrame(bar_rows, schema=BARS_SCHEMA)

    action_rows = [
        {
            "snapshot_id": snapshot_id,
            "instrument_id": split_instrument.instrument_id,
            "action_id": f"{snapshot_id}-split-0001",
            "action_type": "split",
            "announcement_known_at": datetime.combine(
                split_session - timedelta(days=14), POST_CLOSE_CUTOFF_TIME
            ),
            "effective_date": split_session,
            "payment_date": split_session,
            "amount_or_ratio": 2.0,
        }
    ]
    actions = pl.DataFrame(action_rows, schema=ACTIONS_SCHEMA)

    return FixtureBundle(
        snapshot_id=snapshot_id,
        bars=bars,
        actions=actions,
        sessions=sessions,
        universe=universe,
        split_instrument_id=split_instrument.instrument_id,
        split_session=split_session,
        delayed_instrument_id=delayed_instrument.instrument_id,
        delayed_session=delayed_session,
        missing_open_instrument_id=missing_open_instrument.instrument_id,
        missing_open_session=missing_open_session,
        suspended_instrument_id=suspended_instrument.instrument_id,
        suspended_session=suspended_session,
    )


def write_bundle(bundle: FixtureBundle, out_dir: Path) -> dict[str, Path]:
    """Write bars/actions Parquet files; returns dataset_kind -> path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bars_path = out_dir / "bars.parquet"
    actions_path = out_dir / "actions.parquet"
    bundle.bars.write_parquet(bars_path)
    bundle.actions.write_parquet(actions_path)
    return {"bars": bars_path, "actions": actions_path}
