"""Reward suite: six components, the composite total, and the weight invariant."""

from __future__ import annotations

from rsql.rewards.composite import (
    DEFAULT_WEIGHTS,
    RewardEvaluator,
    advantages,
    check_weight_invariant,
    context_for_record,
)


class StubJudge:
    name = "stub"

    def __init__(self, value: float):
        self.value = value
        self.calls = 0

    def score_raw(self, question, hint, gold_sql, predicted_sql):
        self.calls += 1
        return self.value

    def stats(self):
        return {"judge": "stub", "calls": self.calls}


def wrap(sql: str, reasoning: str = "think") -> str:
    return f"<reasoning>\n{reasoning}\n</reasoning>\n<answer>\n```sql\n{sql}\n```\n</answer>"


def test_correct_candidate_scores_full_marks(cfg, first_record):
    evaluator = RewardEvaluator(cfg, judge=StubJudge(0.0))
    ctx = context_for_record(first_record, cfg)
    assert ctx.gold_exec.ok, ctx.gold_exec.error
    result = evaluator.evaluate(ctx, wrap(first_record.gold_sql))
    assert result.rewards == {
        "exec": 1.0, "judge": 1.0, "syntax": 1.0, "schema": 1.0, "ngram": 1.0, "format": 1.0,
    }
    assert result.total == sum(DEFAULT_WEIGHTS.values())  # 3+2+1+1+1+1 = 9


def test_judge_is_only_called_for_wrong_queries(cfg, first_record):
    judge = StubJudge(1.5)
    evaluator = RewardEvaluator(cfg, judge=judge)
    ctx = context_for_record(first_record, cfg)
    evaluator.evaluate(ctx, wrap(first_record.gold_sql))
    assert judge.calls == 0
    evaluator.evaluate(ctx, wrap("SELECT 'nope' AS wrong"))
    assert judge.calls == 1


def test_judge_raw_score_is_normalised_by_two(cfg, first_record):
    """Figure 2 shows a 1.5 rubric score reported as 0.75."""
    evaluator = RewardEvaluator(cfg, judge=StubJudge(1.5))
    ctx = context_for_record(first_record, cfg)
    result = evaluator.evaluate(ctx, wrap("SELECT 'nope' AS wrong"))
    assert result.rewards["judge"] == 0.75
    assert result.detail["judge"]["raw"] == 1.5


def test_wrong_but_executable_query_keeps_partial_credit(cfg, first_record):
    evaluator = RewardEvaluator(cfg, judge=StubJudge(1.0))
    ctx = context_for_record(first_record, cfg)
    result = evaluator.evaluate(ctx, wrap("SELECT COUNT(*) FROM schools"))
    assert result.rewards["exec"] == 0.0
    assert result.rewards["syntax"] == 1.0
    assert result.rewards["format"] == 1.0
    assert 0.0 < result.total < sum(DEFAULT_WEIGHTS.values())


def test_unexecutable_query_loses_syntax_reward(cfg, first_record):
    evaluator = RewardEvaluator(cfg, judge=StubJudge(0.0))
    ctx = context_for_record(first_record, cfg)
    result = evaluator.evaluate(ctx, wrap("SELECT missing FROM schools"))
    assert result.rewards["exec"] == 0.0
    assert result.rewards["syntax"] == 0.0


def test_unparsable_query_scores_zero_schema_ngram(cfg, first_record):
    evaluator = RewardEvaluator(cfg, judge=StubJudge(0.0))
    ctx = context_for_record(first_record, cfg)
    result = evaluator.evaluate(ctx, wrap("SELEKT nope FROM"))
    assert result.rewards["schema"] == 0.0
    assert result.rewards["exec"] == 0.0


def test_missing_format_tags_lose_format_reward(cfg, first_record):
    evaluator = RewardEvaluator(cfg, judge=StubJudge(0.0))
    ctx = context_for_record(first_record, cfg)
    result = evaluator.evaluate(ctx, first_record.gold_sql)
    assert result.rewards["format"] == 0.0
    assert result.rewards["exec"] == 1.0


def test_disabled_reward_does_not_contribute(cfg, first_record):
    patched = dict(cfg)
    patched["rewards"] = dict(cfg["rewards"])
    patched["rewards"]["enabled"] = ["exec", "syntax", "format"]
    evaluator = RewardEvaluator(patched, judge=StubJudge(2.0))
    ctx = context_for_record(first_record, patched)
    result = evaluator.evaluate(ctx, wrap(first_record.gold_sql))
    assert result.rewards["judge"] == 0.0
    assert result.total == 3 + 1 + 1


def test_group_evaluation(cfg, first_record):
    evaluator = RewardEvaluator(cfg, judge=StubJudge(1.0))
    ctx = context_for_record(first_record, cfg)
    group = evaluator.evaluate_group(
        ctx, [wrap(first_record.gold_sql), wrap("SELECT 'nope' AS wrong"), wrap(first_record.gold_sql)]
    )
    assert len(group) == 3
    assert group[0].total == group[2].total > group[1].total


def test_advantage_is_reward_minus_group_mean():
    rewards = [9.0, 6.0, 3.0]
    adv = advantages(rewards)
    assert adv[0] > 0 > adv[2]
    assert abs(sum(adv)) < 1e-9
    assert abs(adv[1] - 0.0) < 1e-9


def test_advantage_std_scaling():
    rewards = [9.0, 6.0, 3.0]
    adv = advantages(rewards, scale="std")
    assert abs(abs(adv[0]) - abs(adv[2])) < 1e-6
    assert abs(sum(adv)) < 1e-6


def test_empty_advantage():
    assert advantages([]) == []


def test_weight_invariant_holds_for_paper_weights(cfg):
    ok, evidence = check_weight_invariant(cfg)
    assert ok, evidence
    assert evidence["max_incorrect"] == 6.0
    assert evidence["min_correct"] == 7.0
    assert evidence["margin"] == 1.0

