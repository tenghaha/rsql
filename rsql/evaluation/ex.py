"""Offline evaluation.

The primary metric is the paper's: execution accuracy (EX), "requiring exact row match".
``executor.mode`` selects the comparison:

* ``multiset`` (default) -- the exact same rows including duplicates, i.e. "exact row match";
* ``set`` -- the official BIRD leaderboard comparison, where duplicate rows are ignored.

The run also reports the diagnostics the paper uses in Table 1: syntax rate, schema-item
Jaccard and n-gram Jaccard.
"""

from __future__ import annotations

import json
import os

import sqlglot

from ..data import bird
from ..exec_sql import execute, results_equal
from ..linking.items import items_from_sql
from ..similarity import ngram_jaccard, schema_jaccard

__all__ = ["evaluate_predictions", "load_predictions", "write_details", "EvalSettings"]


class EvalSettings:
    def __init__(self, cfg: dict):
        exe = cfg.get("executor") or {}
        self.mode = str(exe.get("mode", "multiset"))
        self.timeout = float(exe.get("timeout_seconds", 15))
        self.ndigits = int(exe.get("numeric_ndigits", 6))
        ngram_cfg = (cfg.get("rewards") or {}).get("ngram") or {}
        self.ngram_n = int(ngram_cfg.get("n", 2))
        self.ngram_unit = str(ngram_cfg.get("unit", "token"))
        self.cfg = cfg


def load_predictions(path: str) -> list[dict]:
    rows: list[dict] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _parses(sql: str) -> bool:
    if not sql or not sql.strip():
        return False
    try:
        return sqlglot.parse_one(sql, read="sqlite") is not None
    except Exception:  # noqa: BLE001 - any parse failure counts as invalid syntax
        return False


def evaluate_predictions(predictions: list[dict], cfg: dict) -> list[dict]:
    settings = EvalSettings(cfg)
    details: list[dict] = []
    for row in predictions:
        split = row.get("split") or "dev"
        db_id = row["db_id"]
        db_file = bird.db_path(split, db_id, cfg)
        pred_sql = (row.get("pred_sql") or "").strip()
        gold_sql = row.get("gold_sql") or ""

        pred_exec = execute(pred_sql, db_file, timeout=settings.timeout) if pred_sql else None
        gold_exec = execute(gold_sql, db_file, timeout=settings.timeout)
        ex_match = bool(
            pred_exec and pred_exec.ok and gold_exec.ok
            and results_equal(pred_exec, gold_exec, mode=settings.mode, ndigits=settings.ndigits)
        )
        pred_items = items_from_sql(pred_sql)
        gold_items = items_from_sql(gold_sql)
        details.append({
            "qid": row.get("qid"),
            "db_id": db_id,
            "difficulty": row.get("difficulty") or "",
            "ex": 1 if ex_match else 0,
            "exec_ok": bool(pred_exec and pred_exec.ok),
            "syntax_ok": _parses(pred_sql),
            "format_ok": bool(row.get("format_ok")),
            "schema_jaccard": round(schema_jaccard(pred_items.items, gold_items.items), 4),
            "ngram_jaccard": round(
                ngram_jaccard(pred_sql, gold_sql, n=settings.ngram_n, unit=settings.ngram_unit), 4
            ),
            "pred_sql": pred_sql,
            "gold_sql": gold_sql,
            "pred_rows": len(pred_exec.rows) if pred_exec and pred_exec.ok else None,
            "gold_rows": len(gold_exec.rows) if gold_exec.ok else None,
            "gold_exec_failed": not gold_exec.ok,
            "error": (pred_exec.error if pred_exec and not pred_exec.ok else None),
            "link_tables": row.get("link_tables") or [],
            "backend": row.get("backend"),
        })
    return details


def write_details(details: list[dict], path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(details, fh, ensure_ascii=False, indent=1)
    return path
