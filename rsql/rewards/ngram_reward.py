"""Reward 5 -- n-gram similarity.

Jaccard over n-grams of the candidate and gold SQL. The paper uses ``N=2`` and shows a
worked example (Figure 2) where the only difference is one identifier; that example is
reproduced exactly (0.8) by the token definition in :mod:`rsql.similarity`, which is why
``unit: token`` is the default.
"""

from __future__ import annotations

from ..similarity import ngram_jaccard, sql_tokens
from .base import Candidate, RewardContext

__all__ = ["score"]


def score(ctx: RewardContext, candidate: Candidate) -> tuple[float, dict]:
    cfg = (ctx.cfg.get("rewards") or {}).get("ngram") or {}
    n = int(cfg.get("n", 2))
    unit = str(cfg.get("unit", "token"))
    if not candidate.sql:
        return 0.0, {"reason": "no_sql"}
    value = ngram_jaccard(candidate.sql, ctx.gold_sql, n=n, unit=unit)
    return value, {
        "n": n,
        "unit": unit,
        "pred_tokens": len(sql_tokens(candidate.sql)) if unit == "token" else len(candidate.sql),
        "gold_tokens": len(sql_tokens(ctx.gold_sql)) if unit == "token" else len(ctx.gold_sql),
    }
