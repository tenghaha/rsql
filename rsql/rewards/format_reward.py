"""Reward 6 -- format.

Outputs that follow the requested ``<reasoning>``/``<answer>`` structure get a reward
boost; the paper notes this is what triggers zero-shot chain-of-thought and that the format
reward is learned first during training (A.1).

For the "no reasoning" ablation (Table 1) the prompt asks for a bare ```sql block, so
``rewards.format.require_reasoning: false`` switches the check accordingly.
"""

from __future__ import annotations

from .base import Candidate, RewardContext

__all__ = ["score"]


def score(ctx: RewardContext, candidate: Candidate) -> tuple[float, dict]:
    cfg = (ctx.cfg.get("rewards") or {}).get("format") or {}
    require_reasoning = bool(cfg.get("require_reasoning", True))
    parsed = candidate.parsed
    if require_reasoning:
        ok = parsed.format_ok
        reason = "structured" if ok else _reason(parsed)
    else:
        ok = bool(parsed.has_sql_fence and parsed.sql.strip()) or bool(parsed.sql.strip())
        reason = "sql_only" if ok else "no_sql_block"
    return (1.0 if ok else 0.0), {
        "reason": reason,
        "has_reasoning_tag": parsed.has_reasoning_tag,
        "has_answer_tag": parsed.has_answer_tag,
        "has_sql_fence": parsed.has_sql_fence,
        "require_reasoning": require_reasoning,
    }


def _reason(parsed) -> str:
    if not parsed.has_reasoning_tag:
        return "missing_reasoning_tag"
    if not parsed.reasoning.strip():
        return "empty_reasoning"
    if not parsed.has_answer_tag:
        return "missing_answer_tag"
    if not parsed.has_sql_fence:
        return "missing_sql_fence"
    if not parsed.sql.strip():
        return "empty_sql"
    return "malformed"
