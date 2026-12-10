"""Run B scaffold: the top-K policy plumbing, independent of Week 3's
eventual real LightGBM model."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from edgecore.data.time_contract import POST_CLOSE_CUTOFF_TIME
from edgecore.models.topk_lgbm import NotYetFittedModel, build_topk_policy
from edgecore.simulate.engine import DecisionContext


def _ctx(universe: list[str]) -> DecisionContext:
    session = date(2026, 1, 9)
    return DecisionContext(
        decision_session=session,
        cutoff_at=datetime.combine(session, POST_CLOSE_CUTOFF_TIME),
        positions={},
        cash_paise=0,
        nav_paise=0,
        price_lookup={},
        universe=universe,
    )


class _FakeScoreModel:
    def __init__(self, scores: dict[str, float]) -> None:
        self._scores = scores

    def score(self, ctx: DecisionContext, instrument_id: str) -> float | None:
        return self._scores.get(instrument_id)


def test_build_topk_policy_reuses_momentum_selection_logic() -> None:
    model = _FakeScoreModel({"A": 0.9, "B": 0.5, "C": -0.1})
    policy = build_topk_policy(model, k=2)
    weights = policy(_ctx(["A", "B", "C"]))
    assert weights == {"A": 0.5, "B": 0.5}  # top 2, both positive, equal weight


def test_build_topk_policy_excludes_non_positive_scores() -> None:
    model = _FakeScoreModel({"A": 0.1, "B": -0.2})
    policy = build_topk_policy(model, k=2)
    assert policy(_ctx(["A", "B"])) == {"A": 1.0}


def test_build_topk_policy_skips_instruments_with_no_score() -> None:
    model = _FakeScoreModel({"A": 0.1})  # "B" absent -> None
    policy = build_topk_policy(model, k=2)
    assert policy(_ctx(["A", "B"])) == {"A": 1.0}


def test_not_yet_fitted_model_raises_when_actually_scored() -> None:
    with pytest.raises(NotImplementedError):
        NotYetFittedModel().score(_ctx(["A"]), "A")


def test_not_yet_fitted_model_is_a_valid_score_model_for_construction() -> None:
    # Building the policy should not require scoring anything up front.
    policy = build_topk_policy(NotYetFittedModel(), k=2)
    with pytest.raises(NotImplementedError):
        policy(_ctx(["A"]))
