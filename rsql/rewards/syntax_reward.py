"""Reward 3 -- syntax check.

The paper's wording is "a positive score is assigned when the generated SQL query is
syntactically valid **and** executes without errors, regardless of whether it returns the
exact correct result". So both conditions are required by default; ``rewards.syntax.
require_exec: false`` keeps only the parse test (useful for diagnosing a model that writes
parsable-but-unrunnable SQL).
"""

from __future__ import annotations

from .base import Candidate, RewardContext

__all__ = ["score"]


def score(ctx: RewardContext, candidate: Candidate) -> tuple[float, dict]:
    syntax_cfg = (ctx.cfg.get("rewards") or {}).get("syntax") or {}
    require_exec = bool(syntax_cfg.get("require_exec", True))
    if candidate.ast is None:
        return 0.0, {"reason": "parse_error", "error": candidate.parse_error}
    if require_exec:
        if candidate.exec_result is None:
            return 0.0, {"reason": "no_exec"}
        if not candidate.exec_result.ok:
            blocked = candidate.exec_result.blocked
            return 0.0, {"reason": "blocked" if blocked else "exec_error",
                         "error": candidate.exec_result.error}
    return 1.0, {"reason": "valid"}
