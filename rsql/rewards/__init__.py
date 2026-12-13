"""Reward pieces and the composite used by GRPO (Algorithm 1, appendix A.7)."""

from __future__ import annotations

from .composite import RewardEvaluator, advantages, check_weight_invariant

__all__ = ["RewardEvaluator", "advantages", "check_weight_invariant"]
