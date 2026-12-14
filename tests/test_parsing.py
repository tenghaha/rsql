"""Completion parsing + format reward."""

from __future__ import annotations

from rsql.parsing import parse_completion

GOOD = """<reasoning>
We need the highest eligible free rate. Join not needed; filter county = Alameda.
</reasoning>
<answer>
```sql
SELECT MAX(`Free Meal Count (K-12)`) FROM frpm WHERE `County Name` = 'Alameda'
```
</answer>"""


def test_well_formed_completion():
    parsed = parse_completion(GOOD)
    assert parsed.has_reasoning_tag and parsed.has_answer_tag and parsed.has_sql_fence
    assert parsed.format_ok
    assert parsed.reasoning.startswith("We need")
    assert parsed.sql.startswith("SELECT MAX(")


def test_missing_reasoning_tag_fails_format():
    parsed = parse_completion("<answer>\n```sql\nSELECT 1\n```\n</answer>")
    assert not parsed.format_ok
    assert parsed.sql == "SELECT 1"


def test_missing_answer_tag_still_extracts_sql():
    parsed = parse_completion("<reasoning>think</reasoning>\n```sql\nSELECT 2\n```")
    assert not parsed.has_answer_tag
    assert not parsed.format_ok
    assert parsed.sql == "SELECT 2"


def test_empty_reasoning_fails_format():
    parsed = parse_completion("<reasoning>   </reasoning><answer>\n```sql\nSELECT 1\n```\n</answer>")
    assert parsed.has_reasoning_tag
    assert not parsed.format_ok


def test_fence_outside_answer_does_not_count():
    parsed = parse_completion("<reasoning>t</reasoning><answer>SELECT 1</answer>\n```sql\nSELECT 3\n```")
    assert parsed.has_answer_tag
    assert not parsed.has_sql_fence
    assert not parsed.format_ok


def test_truncated_completion_does_not_raise():
    parsed = parse_completion("<reasoning>half a thou")
    assert parsed.sql == ""
    assert not parsed.format_ok


def test_bare_sql_statement_is_extracted():
    parsed = parse_completion("Sure, here it is:\nSELECT COUNT(*) FROM schools;")
    assert parsed.sql.lower().startswith("select count(*)")
    assert not parsed.format_ok


def test_empty_completion():
    parsed = parse_completion("")
    assert parsed.sql == "" and not parsed.format_ok


def test_incomplete_answer_cannot_extract_words_from_reasoning():
    text = "<reasoning>Join with the first table.</reasoning><answer>\n```sql\nSELECT x FROM"
    parsed = parse_completion(text)
    assert parsed.sql == "SELECT x FROM"
    assert not parsed.format_ok


def test_unfinished_reasoning_is_not_a_query():
    assert not parse_completion("<reasoning>Start with the candidate; SELECT 1").sql


def test_sql_after_reasoning_without_answer_tags():
    text = "<reasoning>Think with care.</reasoning>\nSELECT 2;"
    assert parse_completion(text).sql == "SELECT 2"
