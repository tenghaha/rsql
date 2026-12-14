"""Parse a model completion into ``<reasoning>`` + SQL.

The paper's GRPO prompt requires exactly::

    <reasoning> ... </reasoning>
    <answer>
    ```sql
    ...
    ```
    </answer>

Reward 6 (format) checks this structure; the training loop and the inference runner
both consume :class:`ParsedOutput` so they can never disagree about what "the answer" is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["ParsedOutput", "parse_completion", "extract_sql"]

_RE_REASONING = re.compile(r"<reasoning>(.*?)</reasoning>", re.DOTALL | re.IGNORECASE)
_RE_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)
_RE_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_RE_FENCE_ANY = re.compile(r"```[a-zA-Z]*\s*(.*?)\s*```", re.DOTALL)
_RE_STATEMENT = re.compile(r"(?:WITH|SELECT)\b.*?(?:;|$)", re.DOTALL | re.IGNORECASE)

REASONING_OPEN = "<reasoning>"
REASONING_CLOSE = "</reasoning>"
ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "</answer>"


@dataclass
class ParsedOutput:
    text: str
    reasoning: str = ""
    sql: str = ""
    has_reasoning_tag: bool = False
    has_answer_tag: bool = False
    has_sql_fence: bool = False
    source: str = "none"  # reasoning-tag | answer-tag | fence | statement | none

    @property
    def format_ok(self) -> bool:
        """Reward 6: both tags present, reasoning non-empty, and a fenced SQL answer."""
        return (
            self.has_reasoning_tag
            and bool(self.reasoning.strip())
            and self.has_answer_tag
            and self.has_sql_fence
            and bool(self.sql.strip())
        )

    def as_dict(self) -> dict:
        return {
            "reasoning": self.reasoning,
            "sql": self.sql,
            "format_ok": self.format_ok,
            "source": self.source,
            "has_reasoning_tag": self.has_reasoning_tag,
            "has_answer_tag": self.has_answer_tag,
            "has_sql_fence": self.has_sql_fence,
        }


def extract_sql(text: str) -> tuple[str, str, bool]:
    """Best-effort SQL extraction; returns ``(sql, source, had_fence)``."""
    if not text:
        return "", "none", False
    answer_match = _RE_ANSWER.search(text)
    if answer_match:
        scope = answer_match.group(1)
    else:
        # A truncated answer must never fall back to SQL-like words in reasoning.
        opening = re.search(r"<answer>", text, re.IGNORECASE)
        if opening:
            scope = text[opening.end():]
        else:
            scope = _RE_REASONING.sub("", text)
            scope = re.split(r"<reasoning>", scope, maxsplit=1, flags=re.IGNORECASE)[0]
    fence = _RE_FENCE.search(scope)
    if fence:
        return fence.group(1).strip(), "answer-tag" if answer_match else "fence", True
    fence_any = _RE_FENCE_ANY.search(scope)
    if fence_any:
        return fence_any.group(1).strip(), "fence", False
    statement = _RE_STATEMENT.search(scope)
    if statement:
        return statement.group(0).strip().rstrip(";"), "statement", False
    return "", "none", False


def parse_completion(text: str) -> ParsedOutput:
    """Split a raw completion into reasoning and SQL without ever raising."""
    parsed = ParsedOutput(text=text or "")
    if not parsed.text:
        return parsed

    reasoning = _RE_REASONING.search(parsed.text)
    if reasoning:
        parsed.has_reasoning_tag = True
        parsed.reasoning = reasoning.group(1).strip()
    answer = _RE_ANSWER.search(parsed.text)
    parsed.has_answer_tag = bool(answer)

    sql, source, _ = extract_sql(parsed.text)
    parsed.sql = sql
    parsed.source = source
    # the fenced block must live inside <answer>: that is the structure the prompt asks
    # for, so a fence floating elsewhere does not earn the format reward.
    if answer:
        parsed.has_sql_fence = bool(_RE_FENCE.search(answer.group(1)))
    return parsed
