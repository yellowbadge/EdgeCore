"""Fixed top-K ranking baseline (blueprint benchmark Run B: "plain LightGBM
ranking plus fixed top-K"). The actual LightGBM model fit is Week 3
(ML-01); this module scaffolds the policy-shaped interface around it now so
Week 3 only has to supply a `ScoreModel`, not rebuild the ranking/weighting
plumbing that Run A (momentum.py) already established and tested.
"""

from __future__ import annotations

from typing import Protocol

from edgecore.models.momentum import rank_candidates, top_k_target_weights
from edgecore.simulate.engine import DecisionContext, PolicyFn


class ScoreModel(Protocol):
    """What Week 3's fitted LightGBM ranker must provide: a score per
    instrument at a decision cutoff, or None if it can't score that name
    yet (e.g. insufficient feature history)."""

    def score(self, ctx: DecisionContext, instrument_id: str) -> float | None: ...


def build_topk_policy(score_model: ScoreModel, k: int) -> PolicyFn:
    """Run B scaffold: identical top-K selection to Run A (momentum.py),
    differing only in how each candidate's score is produced -- this is
    what isolates "the adaptive hurdle" as the one changing variable when
    comparing benchmark arms (blueprint §02 Benchmark contract)."""

    def policy(ctx: DecisionContext) -> dict[str, float]:
        scores: dict[str, float] = {}
        for instrument_id in ctx.universe:
            score = score_model.score(ctx, instrument_id)
            if score is not None:
                scores[instrument_id] = score
        ranked = rank_candidates(scores)
        return top_k_target_weights(ranked, k)

    return policy


class NotYetFittedModel:
    """Placeholder ScoreModel so `build_topk_policy` is callable and
    testable before Week 3 supplies a real fitted LightGBM ranker. Exists
    for interface/plumbing tests only -- raises if actually asked to score."""

    def score(self, ctx: DecisionContext, instrument_id: str) -> float | None:
        raise NotImplementedError(
            "LightGBM ranking model is Week 3 (ML-01) -- not yet implemented"
        )
