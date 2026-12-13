"""Aggregate metrics: EX plus the diagnostics used in the paper's Table 1."""

from __future__ import annotations

import collections

from .ex import EvalSettings, evaluate_predictions

__all__ = ["aggregate", "evaluate_and_aggregate", "DIFFICULTY_ORDER"]

DIFFICULTY_ORDER = ("simple", "moderate", "challenging")

_METRICS = {
    "ex": "EX",
    "exec_ok": "exec rate",
    "syntax_ok": "syntax",
    "format_ok": "format",
    "schema_jaccard": "schema Jaccard",
    "ngram_jaccard": "n-gram Jaccard",
}


def _mean(values) -> float:
    values = list(values)
    return round(sum(values) / len(values), 4) if values else 0.0


def _slice(details: list[dict]) -> dict:
    return {
        "n": len(details),
        "ex": _mean(row["ex"] for row in details),
        "exec_rate": _mean(row["exec_ok"] for row in details),
        "syntax_rate": _mean(row["syntax_ok"] for row in details),
        "format_rate": _mean(row["format_ok"] for row in details),
        "schema_jaccard": _mean(row["schema_jaccard"] for row in details),
        "ngram_jaccard": _mean(row["ngram_jaccard"] for row in details),
        "gold_exec_failed": sum(1 for row in details if row["gold_exec_failed"]),
    }


def aggregate(details: list[dict], predictions: list[dict] | None = None) -> dict:
    overall = _slice(details)
    by_difficulty: dict[str, dict] = {}
    grouped = collections.defaultdict(list)
    for row in details:
        grouped[row.get("difficulty") or "unknown"].append(row)
    for name in DIFFICULTY_ORDER:
        if name in grouped:
            by_difficulty[name] = _slice(grouped[name])
    for name, rows in grouped.items():
        if name not in by_difficulty:
            by_difficulty[name] = _slice(rows)

    by_db: dict[str, dict] = {}
    for name in sorted({row["db_id"] for row in details}):
        by_db[name] = _slice([row for row in details if row["db_id"] == name])

    meta = {}
    if predictions:
        meta["backend"] = predictions[0].get("backend")
        meta["link_mode"] = predictions[0].get("link_mode")
        meta["n_candidates"] = _mean(row.get("n_candidates") or 1 for row in predictions)
        meta["self_corrected"] = sum(1 for row in predictions if row.get("self_corrected"))
    return {"overall": overall, "by_difficulty": by_difficulty, "by_db": by_db, "meta": meta}


def evaluate_and_aggregate(predictions: list[dict], cfg: dict) -> tuple[list[dict], dict]:
    details = evaluate_predictions(predictions, cfg)
    return details, aggregate(details, predictions)
