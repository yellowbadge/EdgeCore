"""Momentum reference baseline (blueprint benchmark Run A) and the ranking
scaffold shared with Run B ("plain LightGBM ranking plus fixed top-K" --
the actual LightGBM model arrives in Week 3 / ML-01; this module supplies
the top-K selection machinery both arms share).

Blueprint §06 Week 2: "momentum and fixed top-K LightGBM scaffolding."
Blueprint §02 forecast features already specify the lookback: "5/20/60-session
returns ... peer-relative momentum" -- this baseline uses the 20-session
return, the middle of that trio, as its ranking score.
"""

from __future__ import annotations

from dataclasses import dataclass

from edgecore.simulate.engine import DecisionContext, PolicyFn

MOMENTUM_LOOKBACK_SESSIONS = 20


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    instrument_id: str
    score: float


def trailing_return(
    ctx: DecisionContext, instrument_id: str, lookback: int = MOMENTUM_LOOKBACK_SESSIONS
) -> float | None:
    """(price_now / price_lookback_sessions_ago) - 1, using only prices known
    at the decision cutoff. Returns None if there isn't enough matured
    history for this instrument yet (caller should exclude it, not zero-fill)."""
    session = ctx.decision_session
    now_bar = ctx.price_lookup.get((instrument_id, session))
    if now_bar is None or now_bar.raw_close is None:
        return None

    candidate_dates = sorted(
        {s for (inst, s) in ctx.price_lookup if inst == instrument_id and s <= session}
    )
    if len(candidate_dates) <= lookback:
        return None
    past_session = candidate_dates[-1 - lookback]
    past_bar = ctx.price_lookup.get((instrument_id, past_session))
    if past_bar is None or past_bar.raw_close is None or past_bar.raw_close == 0:
        return None

    return (now_bar.raw_close / past_bar.raw_close) - 1.0


def rank_candidates(scores: dict[str, float]) -> list[RankedCandidate]:
    """Sort descending by score; stable tie-break by instrument_id so output
    is deterministic regardless of dict insertion order."""
    return sorted(
        (RankedCandidate(instrument_id=i, score=s) for i, s in scores.items()),
        key=lambda c: (-c.score, c.instrument_id),
    )


def top_k_target_weights(ranked: list[RankedCandidate], k: int) -> dict[str, float]:
    """Equal-weight the top K candidates with strictly positive momentum.

    A non-positive score means "flat or falling" -- not short-worthy in a
    long-only book just because it ranks above something worse -- so it's
    excluded even if that leaves fewer than k names (the remainder is
    implicitly cash, same as holding no view on anything).
    """
    selected = [c for c in ranked[:k] if c.score > 0]
    if not selected:
        return {}
    weight = 1.0 / len(selected)
    return {c.instrument_id: weight for c in selected}


def build_momentum_policy(
    k: int, lookback: int = MOMENTUM_LOOKBACK_SESSIONS
) -> PolicyFn:
    """Factory producing a PolicyFn (blueprint Run A: "momentum reference")."""

    def policy(ctx: DecisionContext) -> dict[str, float]:
        scores: dict[str, float] = {}
        for instrument_id in ctx.universe:
            score = trailing_return(ctx, instrument_id, lookback)
            if score is not None:
                scores[instrument_id] = score
        ranked = rank_candidates(scores)
        return top_k_target_weights(ranked, k)

    return policy
