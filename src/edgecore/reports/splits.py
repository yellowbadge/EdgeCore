"""Chronological train/tune/test split with a purge embargo (blueprint §02
Benchmark contract):

    Split chronologically into training, tuning/calibration and a locked
    final test. Use purged walk-forward folds: any training label whose
    outcome window overlaps a validation period is dropped; use a
    five-session embargo or longer if label span requires.

A label computed from training-period data can "mature" (its outcome
session arrives) after the training window ends. If that maturity date
falls inside the tuning or test window, that label leaked information
from a held-out period into training. Dropping it outright is awkward in
this walk-forward design (the forecaster already refuses to use a label
before its target session -- see walk_forward_never_trains_on_a_label_
the_current_session_cannot_know), so instead this reserves a gap of
embargo_sessions, >= the label horizon, directly after the training
window and after the tuning window, and simply excludes those embargoed
sessions from every split. No session in the embargo gap is ever a
decision session for tuning or test, so no label matured during it can
leak into either.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True, slots=True)
class PurgedSplit:
    train: list[date]
    tune: list[date]
    test: list[date]


def purged_splits(
    sessions: Sequence[date],
    *,
    train_frac: float = 0.5,
    tune_frac: float = 0.25,
    embargo_sessions: int = 5,
) -> PurgedSplit:
    """sessions must already be chronological. embargo_sessions should be >=
    the longest label horizon any arm's forecaster uses (blueprint: "a
    five-session embargo or longer if label span requires")."""
    if not 0 < train_frac < 1 or not 0 < tune_frac < 1 or train_frac + tune_frac >= 1:
        raise ValueError("train_frac and tune_frac must each be in (0, 1) and sum to < 1")
    if embargo_sessions < 0:
        raise ValueError("embargo_sessions must be >= 0")

    n = len(sessions)
    train_end = int(n * train_frac)
    tune_end = train_end + int(n * tune_frac)

    train = list(sessions[:train_end])
    tune = list(sessions[train_end + embargo_sessions : tune_end])
    test = list(sessions[tune_end + embargo_sessions :])
    return PurgedSplit(train=train, tune=tune, test=test)
