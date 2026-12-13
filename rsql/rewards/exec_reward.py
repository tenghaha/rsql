"""Reward 1 -- execution accuracy (RLEF).

``r_exec = 1[exec(candidate) == exec(gold)]`` exactly as in Algorithm 1. The comparison is
the same one the offline evaluator uses (see :mod:`rsql.exec_sql`), so a training run and a
report can never disagree about what "execution match" means.
"""

from __future__ import annotations

from ..exec_sql import results_equal
from .base import Candidate, RewardContext

__all__ = ["score"]


def score(ctx: RewardContext, candidate: Candidate) -> tuple[float, dict]:
    if candidate.exec_result is None:
        return 0.0, {"reason": "no_sql"}
    gold = ctx.gold_exec
    if not gold.ok:
        return 0.0, {"reason": "gold_exec_failed", "gold_error": gold.error}
    if not candidate.exec_result.ok:
        return 0.0, {"reason": "candidate_exec_failed", "error": candidate.exec_result.error}
    matched = results_equal(candidate.exec_result, gold, mode=ctx.exec_mode, ndigits=ctx.ndigits)
    return (1.0 if matched else 0.0), {
        "reason": "match" if matched else "mismatch",
        "pred_rows": len(candidate.exec_result.rows),
        "gold_rows": len(gold.rows),
        "mode": ctx.exec_mode,
    }
