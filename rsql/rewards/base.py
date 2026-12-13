"""Shared data structures for reward computation."""

from __future__ import annotations

import sqlglot
from sqlglot import exp

from ..exec_sql import ExecResult, execute
from ..linking.items import SchemaItems, extract_items
from ..parsing import ParsedOutput, parse_completion

__all__ = ["Candidate", "RewardContext", "RewardBreakdown", "prepare_candidate"]


class Candidate:
    """One sampled completion plus everything the rewards need about it."""

    __slots__ = ("text", "parsed", "ast", "parse_error", "exec_result", "items", "extra")

    def __init__(self, text: str):
        self.text = text or ""
        self.parsed: ParsedOutput = ParsedOutput(text=self.text)
        self.ast: exp.Expression | None = None
        self.parse_error: str | None = None
        self.exec_result: ExecResult | None = None
        self.items: SchemaItems = SchemaItems()
        self.extra: dict = {}

    @property
    def sql(self) -> str:
        return self.parsed.sql

    @property
    def reasoning(self) -> str:
        return self.parsed.reasoning

    def as_dict(self, include_text: bool = True) -> dict:
        out = {
            "sql": self.sql,
            "reasoning": self.reasoning,
            "parse_error": self.parse_error,
            "format_ok": self.parsed.format_ok,
            "exec": self.exec_result.as_dict() if self.exec_result else None,
            "items": sorted(self.items.items),
        }
        if include_text:
            out["text"] = self.text
        return out


class RewardContext:
    """Everything a reward needs that is *not* candidate-specific."""

    __slots__ = (
        "question", "hint", "db_path", "gold_sql", "gold_exec", "gold_items",
        "cfg", "judge", "exec_mode", "exec_timeout", "ndigits", "qid",
    )

    def __init__(self, question: str, hint: str, db_path: str, gold_sql: str,
                 gold_exec: ExecResult, gold_items: SchemaItems, cfg: dict,
                 judge=None, qid: int = -1):
        self.question = question or ""
        self.hint = hint or ""
        self.db_path = db_path
        self.gold_sql = gold_sql or ""
        self.gold_exec = gold_exec
        self.gold_items = gold_items
        self.cfg = cfg
        self.judge = judge
        self.qid = qid
        exe = cfg.get("executor") or {}
        self.exec_mode = str(exe.get("mode", "multiset"))
        self.exec_timeout = float(exe.get("timeout_seconds", 15))
        self.ndigits = int(exe.get("numeric_ndigits", 6))


class RewardBreakdown:
    __slots__ = ("rewards", "total", "detail")

    def __init__(self, rewards: dict[str, float], total: float, detail: dict | None = None):
        self.rewards = rewards
        self.total = total
        self.detail = detail or {}

    def as_dict(self) -> dict:
        return {"rewards": self.rewards, "total": self.total, "detail": self.detail}


def prepare_candidate(text: str, ctx: RewardContext, dialect: str = "sqlite",
                      exec_cache: dict | None = None) -> Candidate:
    """Parse + execute a candidate exactly once; rewards share the result.

    ``exec_cache`` maps ``sql -> ExecResult`` so duplicate candidates inside one GRPO group
    are not executed twice.
    """
    candidate = Candidate(text)
    candidate.parsed = parse_completion(text)
    if not candidate.sql:
        return candidate
    try:
        candidate.ast = sqlglot.parse_one(candidate.sql, read=dialect)
    except Exception as exc:  # noqa: BLE001 - invalid SQL is a legitimate outcome
        candidate.parse_error = f"{type(exc).__name__}: {exc}"[:300]
        return candidate
    if candidate.ast is None:
        candidate.parse_error = "empty ast"
        return candidate
    try:
        candidate.items = extract_items(candidate.ast)
    except Exception as exc:  # noqa: BLE001 - scoping can still fail on exotic ASTs
        candidate.items = SchemaItems()
        candidate.extra["items_error"] = f"{type(exc).__name__}: {exc}"[:200]
    if exec_cache is not None and candidate.sql in exec_cache:
        candidate.exec_result = exec_cache[candidate.sql]
    else:
        candidate.exec_result = execute(candidate.sql, ctx.db_path, timeout=ctx.exec_timeout)
        if exec_cache is not None:
            exec_cache[candidate.sql] = candidate.exec_result
    return candidate
