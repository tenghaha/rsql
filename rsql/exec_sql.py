"""Read-only SQLite execution + result comparison.

Two jobs:

1. **Safety** -- the BIRD databases are opened through ``file:...?mode=ro&immutable=1``
   and only plain ``SELECT``/``UNION``/``WITH`` statements are executed. Anything that
   could write, attach, or run multiple statements is rejected *before* touching sqlite.
2. **Determinism** -- result rows are normalised (numbers rounded, strings stripped) and
   compared as an order-insensitive multiset, which is the paper's "exact row match"
   reading of execution accuracy.

The same normalisation is reused for reward 5 (execution accuracy) and for the offline
evaluator, so the number reported in a report and the number used during training cannot
drift apart.
"""

from __future__ import annotations

import collections
import os
import re
import sqlite3
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from typing import Any

import sqlglot
from sqlglot import exp

__all__ = [
    "ExecResult",
    "is_read_only_sql",
    "read_only_connect",
    "execute",
    "normalize_value",
    "rows_key",
    "rows_signature",
    "results_equal",
]

_READ_ONLY_TYPES = (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)
_WRITE_WORDS = re.compile(
    r"\b(insert|update|delete|drop|create|alter|attach|detach|pragma|vacuum|replace|truncate)\b",
    re.IGNORECASE,
)


@dataclass
class ExecResult:
    """Outcome of one execution attempt."""

    ok: bool = False
    rows: list[tuple] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    error: str | None = None
    seconds: float = 0.0
    truncated: bool = False
    blocked: bool = False

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "n_rows": len(self.rows),
            "columns": self.columns,
            "error": self.error,
            "seconds": round(self.seconds, 4),
            "truncated": self.truncated,
            "blocked": self.blocked,
        }


def is_read_only_sql(sql: str, dialect: str = "sqlite") -> tuple[bool, str | None]:
    """Return ``(allowed, reason)`` for a single SQL statement."""
    if not sql or not sql.strip():
        return False, "empty"
    if _WRITE_WORDS.search(sql):
        # cheap lexical first pass; the AST pass below is authoritative
        pass
    try:
        statements = sqlglot.parse(sql, read=dialect)
    except Exception as exc:  # noqa: BLE001 - any parse failure means "do not run it"
        return False, f"parse_error: {type(exc).__name__}"
    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        return False, f"expected 1 statement, got {len(statements)}"
    root = statements[0]
    if isinstance(root, exp.With):
        root = root.this
    if not isinstance(root, _READ_ONLY_TYPES):
        return False, f"not a read-only query: {type(root).__name__}"
    if _WRITE_WORDS.search(sql):
        return False, "write keyword in a read-only query"
    return True, None


def read_only_connect(db_path: str) -> sqlite3.Connection:
    """Open a BIRD sqlite file strictly read-only (never creates the file)."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(db_path)
    uri = "file:" + urllib.parse.quote(os.path.abspath(db_path).replace("\\", "/")) + "?mode=ro&immutable=1"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.text_factory = lambda b: b.decode("utf-8", "replace")
    return conn


def execute(
    sql: str,
    db_path: str,
    timeout: float = 15.0,
    max_rows: int = 200_000,
    dialect: str = "sqlite",
) -> ExecResult:
    """Execute ``sql`` read-only, aborting on a wall-clock budget."""
    started = time.perf_counter()
    allowed, reason = is_read_only_sql(sql, dialect=dialect)
    if not allowed:
        return ExecResult(ok=False, error=reason, blocked=True,
                          seconds=time.perf_counter() - started)
    try:
        conn = read_only_connect(db_path)
    except Exception as exc:  # noqa: BLE001 - missing/locked database
        return ExecResult(ok=False, error=f"connect: {exc}",
                          seconds=time.perf_counter() - started)

    state = {"aborted": False}

    def _progress() -> int:
        if time.perf_counter() - started > timeout:
            state["aborted"] = True
            return 1  # non-zero aborts the running statement
        return 0

    conn.set_progress_handler(_progress, 2000)
    try:
        cursor = conn.execute(sql)
        columns = [d[0] for d in cursor.description] if cursor.description else []
        rows = cursor.fetchmany(max_rows + 1)
        truncated = len(rows) > max_rows
        if truncated:
            rows = rows[:max_rows]
        return ExecResult(ok=True, rows=[tuple(r) for r in rows], columns=columns,
                          seconds=time.perf_counter() - started, truncated=truncated)
    except sqlite3.OperationalError as exc:
        message = "timeout" if state["aborted"] else str(exc)
        return ExecResult(ok=False, error=message, seconds=time.perf_counter() - started)
    except Exception as exc:  # noqa: BLE001 - sqlite can raise a variety of errors
        return ExecResult(ok=False, error=f"{type(exc).__name__}: {exc}",
                          seconds=time.perf_counter() - started)
    finally:
        try:
            conn.set_progress_handler(None, 0)
            conn.close()
        except Exception:  # noqa: BLE001 - best effort cleanup
            pass


_NUM_DIGITS = 6


def normalize_value(value: Any, ndigits: int = _NUM_DIGITS):
    """Canonical form used for row comparison (numbers, strings, NULL)."""
    if value is None:
        return ("null",)
    if isinstance(value, bool):
        return ("num", float(int(value)))
    if isinstance(value, (int, float)):
        return ("num", round(float(value), ndigits))
    if isinstance(value, bytes):
        return ("str", value.decode("utf-8", "replace").strip())
    if isinstance(value, str):
        text = value.strip()
        try:
            return ("num", round(float(text), ndigits))
        except (TypeError, ValueError):
            return ("str", text)
    return ("str", str(value))


def rows_key(rows: list[tuple], ndigits: int = _NUM_DIGITS) -> collections.Counter:
    """Order- and column-name-insensitive multiset of normalised rows."""
    return collections.Counter(
        tuple(normalize_value(v, ndigits) for v in row) for row in rows
    )


def rows_signature(rows: list[tuple], ndigits: int = _NUM_DIGITS) -> str:
    """Stable string signature of a result set (used for execution-consistency voting)."""
    key = rows_key(rows, ndigits)
    parts = sorted(
        (repr(row), count) for row, count in key.items()
    )
    return "|".join(f"{row}x{count}" for row, count in parts)


def results_equal(
    pred: ExecResult,
    gold: ExecResult,
    mode: str = "multiset",
    ndigits: int = _NUM_DIGITS,
) -> bool:
    """Execution-accuracy comparison.

    ``multiset`` (default) requires the exact same rows including duplicates;
    ``set`` mirrors the official BIRD leaderboard comparison (duplicates ignored).
    """
    if not (pred.ok and gold.ok):
        return False
    if mode == "set":
        pred_keys = {tuple(normalize_value(v, ndigits) for v in r) for r in pred.rows}
        gold_keys = {tuple(normalize_value(v, ndigits) for v in r) for r in gold.rows}
        return pred_keys == gold_keys
    return rows_key(pred.rows, ndigits) == rows_key(gold.rows, ndigits)
