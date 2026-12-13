"""Candidate selection at inference time.

Only gold-free signals are allowed here. The paper's CHASE-SQL pipeline selects with a
trained pairwise verifier (Qwen2.5-Coder-14B); training such a verifier is out of scope on
this hardware, so the available strategies are:

``first``      the first candidate (greedy decode -> the paper's default setting).
``exec_first`` the first candidate that executes without error.
``exec_vote``  execution self-consistency: group candidates by their result signature and
               take the largest agreeing group (ties -> earliest index).

A judge-based selector is deliberately absent: the judge prompt compares against the gold
query, so using it for selection would leak the answer.
"""

from __future__ import annotations

import collections

from ..exec_sql import execute
from ..parsing import ParsedOutput

__all__ = ["SELECTORS", "select_candidate"]

SELECTORS = ("first", "exec_first", "exec_vote")


def _exec_signature(sql: str, db_path: str, timeout: float, cache: dict) -> str | None:
    if not sql:
        return None
    if sql in cache:
        return cache[sql]
    result = execute(sql, db_path, timeout=timeout)
    signature = None
    if result.ok:
        from ..exec_sql import rows_signature

        signature = rows_signature(result.rows)
    cache[sql] = signature
    return signature


def select_candidate(
    parsed: list[ParsedOutput],
    db_path: str,
    strategy: str = "first",
    timeout: float = 15.0,
) -> tuple[int, dict]:
    """Return ``(index, info)`` of the selected candidate."""
    if not parsed:
        return -1, {"strategy": strategy, "reason": "no_candidates"}
    strategy = (strategy or "first").lower()
    if strategy not in SELECTORS:
        strategy = "first"
    if len(parsed) == 1 or strategy == "first":
        return 0, {"strategy": strategy, "reason": "first"}

    cache: dict[str, str | None] = {}
    signatures = [
        _exec_signature(item.sql, db_path, timeout, cache) for item in parsed
    ]
    if strategy == "exec_first":
        for index, signature in enumerate(signatures):
            if signature is not None:
                return index, {"strategy": strategy, "reason": "first_executable"}
        return 0, {"strategy": strategy, "reason": "none_executable"}

    # exec_vote
    groups: dict[str, list[int]] = collections.defaultdict(list)
    for index, signature in enumerate(signatures):
        if signature is not None:
            groups[signature].append(index)
    if not groups:
        return 0, {"strategy": strategy, "reason": "none_executable"}
    best = max(groups.values(), key=lambda idx: (len(idx), -min(idx)))
    return best[0], {
        "strategy": strategy,
        "reason": "majority_result",
        "votes": len(best),
        "n_groups": len(groups),
    }
