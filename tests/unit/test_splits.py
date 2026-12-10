from __future__ import annotations

from datetime import date, timedelta

import pytest

from edgecore.reports.splits import purged_splits


def _sessions(n: int) -> list[date]:
    start = date(2024, 1, 1)
    return [start + timedelta(days=i) for i in range(n)]


def test_fractions_approximately_sized() -> None:
    sessions = _sessions(100)
    split = purged_splits(sessions, train_frac=0.5, tune_frac=0.25, embargo_sessions=0)
    assert len(split.train) == 50
    assert len(split.tune) == 25
    assert len(split.test) == 25


def test_embargo_excludes_sessions_immediately_after_train_and_tune() -> None:
    sessions = _sessions(100)
    split = purged_splits(sessions, train_frac=0.5, tune_frac=0.25, embargo_sessions=5)
    # The 5 sessions right after train, and the 5 right after tune, belong
    # to neither split -- that's the purge.
    assert sessions[50] not in split.tune
    assert sessions[54] not in split.tune
    assert sessions[55] in split.tune
    assert sessions[75] not in split.test
    assert sessions[79] not in split.test
    assert sessions[80] in split.test


def test_splits_partition_without_overlap() -> None:
    sessions = _sessions(100)
    split = purged_splits(sessions, embargo_sessions=5)
    all_assigned = set(split.train) | set(split.tune) | set(split.test)
    assert not (set(split.train) & set(split.tune))
    assert not (set(split.tune) & set(split.test))
    assert not (set(split.train) & set(split.test))
    assert all_assigned <= set(sessions)


def test_rejects_fractions_that_dont_leave_room_for_test() -> None:
    sessions = _sessions(10)
    with pytest.raises(ValueError):
        purged_splits(sessions, train_frac=0.6, tune_frac=0.5)


def test_rejects_negative_embargo() -> None:
    sessions = _sessions(10)
    with pytest.raises(ValueError):
        purged_splits(sessions, embargo_sessions=-1)
