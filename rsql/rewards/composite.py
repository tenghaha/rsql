"""Composite reward, group advantage and the weight invariant (Algorithm 1).

Reward order and names follow appendix A.7::

    r_i = w_exec*r_exec + w_judge*r_judge + w_syntax*r_syntax
        + w_schema*r_schema + w_ngram*r_ngram + w_format*r_format
    A_i = r_i - (1/G) * sum_j r_j                # no std division in the paper

The paper states the weights are chosen so that no incorrect query can out-score a correct
one. With ``w_exec=3, w_judge=2`` and the rest 1 that holds on the reachable support: a
correct query necessarily parses and executes (``syntax=1``) and, being a real completion,
earns ``format=1``, so its minimum is ``3+2+1+1 = 7``; an incorrect query can at most reach
``2+1+1+1+1 = 6``. :func:`check_weight_invariant` proves this for any weight set instead of
trusting the comment.
"""

from __future__ import annotations

import math

from ..data import bird
from ..exec_sql import ExecResult, execute
from ..linking.items import SchemaItems, items_from_sql
from . import exec_reward, format_reward, judge_reward, ngram_reward, schema_reward, syntax_reward
from .base import Candidate, RewardBreakdown, RewardContext, prepare_candidate

__all__ = [
    "REWARD_ORDER",
    "DEFAULT_WEIGHTS",
    "RewardEvaluator",
    "context_for_record",
    "advantages",
    "check_weight_invariant",
]

REWARD_ORDER = ("exec", "judge", "syntax", "schema", "ngram", "format")

DEFAULT_WEIGHTS = {
    "exec": 3.0,
    "judge": 2.0,
    "syntax": 1.0,
    "schema": 1.0,
    "ngram": 1.0,
    "format": 1.0,
}


def _reward_cfg(cfg: dict) -> dict:
    return cfg.get("rewards") or {}


def weights_of(cfg: dict) -> dict[str, float]:
    raw = _reward_cfg(cfg).get("weights") or {}
    weights = dict(DEFAULT_WEIGHTS)
    for key, value in raw.items():
        if key in weights and value is not None:
            weights[key] = float(value)
    return weights


def enabled_of(cfg: dict) -> list[str]:
    raw = _reward_cfg(cfg).get("enabled")
    if not raw:
        return list(REWARD_ORDER)
    chosen = [name for name in REWARD_ORDER if name in {str(x).lower() for x in raw}]
    return chosen or list(REWARD_ORDER)


def context_for_record(record, cfg: dict, judge=None, exec_timeout: float | None = None) -> RewardContext:
    """Build a :class:`RewardContext`, executing the gold query once."""
    exe_cfg = cfg.get("executor") or {}
    timeout = float(exec_timeout if exec_timeout is not None else exe_cfg.get("timeout_seconds", 15))
    db_file = bird.db_path(getattr(record, "split", ""), record.db_id, cfg)
    gold_sql = getattr(record, "gold_sql", "") or ""
    gold_exec: ExecResult = execute(gold_sql, db_file, timeout=timeout)
    gold_items: SchemaItems = items_from_sql(gold_sql)
    return RewardContext(
        question=getattr(record, "question", ""),
        hint=getattr(record, "hint", ""),
        db_path=db_file,
        gold_sql=gold_sql,
        gold_exec=gold_exec,
        gold_items=gold_items,
        cfg=cfg,
        judge=judge,
        qid=int(getattr(record, "qid", -1)),
    )


class RewardEvaluator:
    """Computes the six rewards for any completion (and for a whole GRPO group)."""

    def __init__(self, cfg: dict, judge=None):
        self.cfg = cfg
        self.judge = judge
        self.weights = weights_of(cfg)
        self.enabled = enabled_of(cfg)
        self._exec_cache: dict[str, ExecResult] = {}
        self.n_candidates = 0

    # -- single candidate ----------------------------------------------------
    def evaluate(self, ctx: RewardContext, text: str,
                 exec_cache: dict | None = None) -> RewardBreakdown:
        cache = exec_cache if exec_cache is not None else self._exec_cache
        if ctx.judge is None and self.judge is not None:
            ctx.judge = self.judge  # the evaluator owns the judge unless a context overrides
        candidate: Candidate = prepare_candidate(text, ctx, exec_cache=cache)
        self.n_candidates += 1

        values: dict[str, float] = {}
        details: dict[str, dict] = {}

        if "exec" in self.enabled:
            values["exec"], details["exec"] = exec_reward.score(ctx, candidate)
        else:
            values["exec"], details["exec"] = 0.0, {"reason": "disabled"}

        if "judge" in self.enabled:
            values["judge"], details["judge"] = judge_reward.score(ctx, candidate, values["exec"])
        else:
            values["judge"], details["judge"] = 0.0, {"reason": "disabled"}

        if "syntax" in self.enabled:
            values["syntax"], details["syntax"] = syntax_reward.score(ctx, candidate)
        else:
            values["syntax"], details["syntax"] = 0.0, {"reason": "disabled"}

        if "schema" in self.enabled:
            values["schema"], details["schema"] = schema_reward.score(ctx, candidate)
        else:
            values["schema"], details["schema"] = 0.0, {"reason": "disabled"}

        if "ngram" in self.enabled:
            values["ngram"], details["ngram"] = ngram_reward.score(ctx, candidate)
        else:
            values["ngram"], details["ngram"] = 0.0, {"reason": "disabled"}

        if "format" in self.enabled:
            values["format"], details["format"] = format_reward.score(ctx, candidate)
        else:
            values["format"], details["format"] = 0.0, {"reason": "disabled"}

        total = sum(self.weights[name] * values[name] for name in REWARD_ORDER)
        details["candidate"] = candidate.as_dict(include_text=False)
        details["weights"] = dict(self.weights)
        return RewardBreakdown(values, round(total, 6), details)

    # -- group ---------------------------------------------------------------
    def evaluate_group(self, ctx: RewardContext, texts: list[str]) -> list[RewardBreakdown]:
        cache: dict[str, ExecResult] = {}
        return [self.evaluate(ctx, text, exec_cache=cache) for text in texts]

    def stats(self) -> dict:
        out = {"candidates_scored": self.n_candidates, "enabled": self.enabled,
               "weights": self.weights}
        if self.judge is not None:
            out["judge"] = self.judge.stats()
        return out


def advantages(rewards: list[float], scale: str = "mean", eps: float = 1e-6) -> list[float]:
    """GRPO advantages ``A_i = r_i - mean(r)``.

    ``scale="std"`` divides by the group standard deviation (what most GRPO codebases do);
    the paper's pseudo-code only centres the rewards, so ``mean`` is the default.
    """
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    centred = [value - mean for value in rewards]
    if scale == "std":
        variance = sum(value * value for value in centred) / len(centred)
        std = math.sqrt(variance)
        return [value / (std + eps) for value in centred]
    return centred


def check_weight_invariant(cfg: dict) -> tuple[bool, dict]:
    """Can an incorrect query out-score a correct one? Returns ``(ok, evidence)``."""
    weights = weights_of(cfg)
    enabled = set(enabled_of(cfg))
    max_incorrect = sum(
        weights[name] for name in REWARD_ORDER if name != "exec" and name in enabled
    )
    # a correct answer necessarily parses+executes (syntax) and is a real completion (format)
    min_correct = sum(weights[name] for name in ("exec", "judge", "syntax", "format")
                      if name in enabled)
    evidence = {
        "max_incorrect": round(max_incorrect, 6),
        "min_correct": round(min_correct, 6),
        "margin": round(min_correct - max_incorrect, 6),
        "enabled": sorted(enabled),
        "weights": {k: v for k, v in weights.items() if k in enabled},
        "assumption": "a correct query parses+executes and has a well-formed completion "
                      "(syntax=1, format=1); judge=1 follows from r_exec=1",
    }
    return min_correct > max_incorrect, evidence
