"""Deterministic schema linker (no network).

Offline stand-in for the paper's Gemini-1.5-Pro schema linking step. Scoring is simple and
explainable:

* table-name terms and column-name terms that appear in the question/hint add score;
* a column whose sampled value is literally mentioned in the question (a county name, a
  school code, ...) adds a large bonus -- the value-retrieval signal CHESS relies on;
* a table also inherits score from its best-scoring columns, otherwise acronym tables such
  as ``frpm`` (BIRD's "Free Meal Count" table) could never be linked;
* primary-key / foreign-key columns of the selected tables are always kept;
* a selected table with no scoring column keeps all of its columns (recall first: the
  training prompt unions the linked schema with the gold schema).

Every decision is written into the returned payload (``table_scores`` / ``column_scores``)
so a bad prompt can be debugged without re-running anything.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["heuristic_link", "split_name_terms"]

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9]*|\d{2,}")
_CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")

_STOPWORDS = {
    "the", "a", "an", "of", "in", "on", "for", "to", "and", "or", "is", "are", "was",
    "were", "be", "by", "with", "that", "this", "what", "which", "who", "whom", "how",
    "many", "much", "list", "give", "show", "find", "get", "all", "each", "per", "from",
    "as", "at", "it", "its", "their", "there", "has", "have", "had", "do", "does", "did",
    "not", "no", "than", "then", "if", "when", "where", "between", "into", "any", "also",
    "please", "can", "you", "me", "we", "count", "number", "total", "average",
    # too common in BIRD questions to be discriminative between tables/columns
    "name", "names", "id", "ids", "value", "values", "type", "code",
}

#: how much a table inherits from its best columns vs. its own name match
_COLUMN_INHERITANCE = 0.5


def split_name_terms(name: str) -> set[str]:
    """``"Free Meal Count (K-12)"`` -> ``{"free", "meal", "count", "k", "12"}``."""
    text = _CAMEL_RE.sub(" ", str(name))
    terms = {token.lower() for token in _WORD_RE.findall(text)}
    return {term for term in terms if term not in _STOPWORDS and len(term) > 1}


@dataclass
class TableScore:
    name: str
    name_score: float
    column_score: float
    order: int

    @property
    def score(self) -> float:
        return self.name_score + _COLUMN_INHERITANCE * self.column_score


def _contains_phrase(text: str, name: str) -> bool:
    phrase = str(name).replace("_", " ").strip().lower()
    return bool(phrase) and phrase in text


def _column_score(column: dict, q_terms: set[str], text: str, is_key: bool) -> float:
    score = 2.0 * len(split_name_terms(column["name"]) & q_terms)
    if _contains_phrase(text, column["name"]):
        score += 1.0
    for phrase in (column.get("description") or "", (column.get("value_description") or "")):
        if phrase and any(term in q_terms for term in split_name_terms(phrase)):
            score += 0.5
    for sample in column.get("samples") or []:
        sample_text = str(sample).strip().lower()
        if len(sample_text) >= 3 and sample_text in text:
            score += 3.0
            break
    if is_key:
        score += 0.75  # keys are cheap to keep and expensive to miss
    return score


def heuristic_link(record, db_entry: dict, cfg: dict) -> dict:
    """Return ``{"tables": [...], "columns": ["table.col", ...], ...}`` for one question."""
    link_cfg = cfg.get("linking") or {}
    max_tables = int(link_cfg.get("max_tables", 8))
    max_columns_per_table = int(link_cfg.get("max_columns_per_table", 24))

    question = (getattr(record, "question", "") or "").strip()
    hint = (getattr(record, "hint", "") or "").strip()
    text = f"{question} {hint}".lower()
    q_terms = {token.lower() for token in _WORD_RE.findall(text)} - _STOPWORDS

    tables = db_entry.get("tables") or []
    column_scores: dict[str, float] = {}
    per_table_scores: dict[str, list[float]] = {}
    table_scores: list[TableScore] = []

    for order, table in enumerate(tables):
        name_terms = split_name_terms(table["name"]) | split_name_terms(table.get("name_human") or "")
        name_score = 2.0 * len(name_terms & q_terms)
        if _contains_phrase(text, table["name"]) or _contains_phrase(text, table.get("name_human") or ""):
            name_score += 1.5

        key_columns = set(table.get("primary_key") or [])
        for fk in table.get("foreign_keys") or []:
            key_columns.add(fk["column"])

        scores: list[float] = []
        for column in table["columns"]:
            value = _column_score(column, q_terms, text, column["name"] in key_columns)
            column_scores[f"{table['name']}.{column['name']}"] = round(value, 3)
            if value > 0:
                scores.append(value)
        per_table_scores[table["name"]] = scores
        top = sorted(scores, reverse=True)[:3]
        table_scores.append(
            TableScore(name=table["name"], name_score=name_score,
                       column_score=sum(top), order=order)
        )

    table_scores.sort(key=lambda item: (-item.score, item.order))
    selected = [item.name for item in table_scores if item.score > 0][:max_tables]
    if not selected and table_scores:
        selected = [table_scores[0].name]

    columns: list[str] = []
    kept_keys: dict[str, list[str]] = {}
    for table in tables:
        if table["name"] not in selected:
            continue
        key_columns = list(table.get("primary_key") or [])
        for fk in table.get("foreign_keys") or []:
            if fk["column"] not in key_columns:
                key_columns.append(fk["column"])
        kept_keys[table["name"]] = key_columns

        scored = sorted(
            ((column_scores.get(f"{table['name']}.{column['name']}", 0.0), column["name"])
             for column in table["columns"]),
            key=lambda item: -item[0],
        )
        keep = [name for score, name in scored[:max_columns_per_table] if score > 0]
        for key in key_columns:
            if key not in keep:
                keep.append(key)
        if not keep:  # recall first: an all-zero table keeps its columns
            keep = [column["name"] for column in table["columns"][:max_columns_per_table]]
        columns.extend(f"{table['name']}.{name}" for name in keep)

    return {
        "mode": "heuristic",
        "tables": selected,
        "columns": columns,
        "table_scores": {item.name: round(item.score, 3) for item in table_scores},
        "column_scores": {key: value for key, value in column_scores.items() if value > 0},
        "key_columns": kept_keys,
    }
