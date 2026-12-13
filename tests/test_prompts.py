"""Prompt templates transcribed from appendix A.3."""

from __future__ import annotations

import re

from rsql.prompts import templates

PLACEHOLDER_RE = re.compile(r"\{(QUESTION|HINT|DATABASE_SCHEMA|GOLD_QUERY|PREDICTED_QUERY|ADMIN_INSTRUCTIONS|PREVIOUS_SQL|ERROR)\}")


def test_grpo_prompt_structure():
    prompt = templates.grpo_prompt("CREATE TABLE t (a INT);", "How many rows?", "hint")
    assert "<reasoning>" in prompt and "</reasoning>" in prompt
    assert "<answer>" in prompt and "</answer>" in prompt
    assert "CREATE TABLE t (a INT);" in prompt
    assert "How many rows?" in prompt
    assert "hint" in prompt
    assert not PLACEHOLDER_RE.search(prompt)


def test_sft_prompt_is_answer_only():
    prompt = templates.sft_prompt("CREATE TABLE t (a INT);", "How many rows?", "")
    assert "<reasoning>" not in prompt
    assert "```sql" in prompt
    assert not PLACEHOLDER_RE.search(prompt)


def test_no_reasoning_prompt_has_no_tags():
    prompt = templates.render(
        templates.NO_REASONING_PROMPT,
        ADMIN_INSTRUCTIONS=templates.ADMIN_INSTRUCTIONS,
        DATABASE_SCHEMA="CREATE TABLE t (a INT);",
        QUESTION="q",
        HINT="",
    )
    assert "<reasoning>" not in prompt
    assert not PLACEHOLDER_RE.search(prompt)


def test_admin_instructions_have_twelve_rules():
    for index in range(1, 13):
        assert re.search(rf"^{index}\.", templates.ADMIN_INSTRUCTIONS, re.MULTILINE), index


def test_judge_prompt_rules_and_slots():
    for index in range(1, 13):
        assert f"{index}. " in templates.JUDGE_PROMPT, index
    rendered = templates.render(
        templates.JUDGE_PROMPT,
        QUESTION="q", HINT="h", GOLD_QUERY="SELECT 1", PREDICTED_QUERY="SELECT 2",
    )
    assert "Gold Query: SELECT 1" in rendered
    assert "Predicted Query: SELECT 2" in rendered
    assert "between 0.0 and 2.0" in rendered
    assert not PLACEHOLDER_RE.search(rendered)


def test_star_prompt_mentions_divide_and_conquer():
    prompt = templates.render(
        templates.STAR_PROMPT,
        ADMIN_INSTRUCTIONS=templates.ADMIN_INSTRUCTIONS,
        DATABASE_SCHEMA="CREATE TABLE t (a INT);",
        QUESTION="q",
        HINT="h",
    )
    assert "recursive divide-and-conquer" in prompt.lower()
    assert not PLACEHOLDER_RE.search(prompt)


def test_four_in_context_examples_exist():
    examples = [
        templates.ICL_REASONING_SQL,
        templates.ICL_QUERY_PLAN,
        templates.ICL_DIVIDE_AND_CONQUER,
        templates.ICL_ACT_SQL,
    ]
    for example in examples:
        assert "ProductCostHistory" in example
        assert "SELECT DISTINCT P.Name" in example


def test_render_leaves_unknown_placeholders_alone():
    out = templates.render("a {QUESTION} b {NOT_A_SLOT} c {lowercase}", QUESTION="Q")
    assert out == "a Q b {NOT_A_SLOT} c {lowercase}"


def test_render_is_brace_safe_for_sql_bodies():
    out = templates.render("{DATABASE_SCHEMA}", DATABASE_SCHEMA="SELECT json_extract(a, '$.b') FROM t")
    assert "$.b" in out
