"""Reward 2 -- LLM-as-a-judge (RLAIF).

``r_judge`` is only computed for candidates whose execution reward is 0 ("This evaluation is
performed exclusively for queries with zero execution accuracy"); correct candidates get 1.

The judge prompt (appendix A.3) asks for a score in ``[0.0, 2.0]``; the pseudo-code wants
``r_judge in [0, 1]``, so the raw score is divided by ``rewards.judge.upper`` (2.0). Figure 2
confirms the scaling: its judge score of 1.5 is displayed as 0.75.
"""

from __future__ import annotations

from ..llm.judge import JudgeBudgetExceeded, MockJudge
from .base import Candidate, RewardContext

__all__ = ["score"]

_FALLBACK = MockJudge()


def score(ctx: RewardContext, candidate: Candidate, exec_value: float) -> tuple[float, dict]:
    judge_cfg = (ctx.cfg.get("rewards") or {}).get("judge") or {}
    upper = float(judge_cfg.get("upper", 2.0))
    if exec_value > 0:
        return 1.0, {"reason": "exec_correct", "raw": upper}
    if ctx.judge is None:
        return 0.0, {"reason": "no_judge"}
    try:
        raw = ctx.judge.score_raw(ctx.question, ctx.hint, ctx.gold_sql, candidate.sql)
        source = "judge"
    except JudgeBudgetExceeded:
        raw = _FALLBACK.score_raw(ctx.question, ctx.hint, ctx.gold_sql, candidate.sql)
        source = "budget_fallback_mock"
    if raw is None:
        return 0.0, {"reason": "judge_failed"}
    value = max(0.0, min(1.0, float(raw) / (upper or 1.0)))
    return value, {"reason": "scored", "raw": raw, "source": source, "upper": upper}
