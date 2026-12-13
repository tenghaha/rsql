"""Reward 4 -- schema linking.

Jaccard similarity between the schema items used by the candidate and by the gold query.
See :mod:`rsql.linking.items` for the exact item definition (tables + qualified columns)
and ``docs/03-rewards.md`` for why this reproduction uses that definition.
"""

from __future__ import annotations

from ..similarity import schema_jaccard
from .base import Candidate, RewardContext

__all__ = ["score"]


def score(ctx: RewardContext, candidate: Candidate) -> tuple[float, dict]:
    if not candidate.items.items:
        return 0.0, {"reason": "no_schema_items"}
    value = schema_jaccard(candidate.items.items, ctx.gold_items.items)
    return value, {
        "pred_items": sorted(candidate.items.items),
        "gold_items": sorted(ctx.gold_items.items),
        "intersection": sorted(candidate.items.items & ctx.gold_items.items),
    }
