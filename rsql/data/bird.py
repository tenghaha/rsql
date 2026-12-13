"""BIRD record loading and split slicing."""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass, field

__all__ = [
    "Record",
    "split_entry",
    "load_questions",
    "load_tables_json",
    "db_path",
    "select_records",
    "guard_full",
]

_DEFAULT_LIMIT = 5
#: largest run that is allowed without an explicit ``--allow-full``
_MAX_UNGUARDED = 200


@dataclass
class Record:
    qid: int
    db_id: str
    question: str
    hint: str = ""
    gold_sql: str = ""
    difficulty: str = ""
    split: str = ""
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "qid": self.qid,
            "db_id": self.db_id,
            "question": self.question,
            "hint": self.hint,
            "gold_sql": self.gold_sql,
            "difficulty": self.difficulty,
            "split": self.split,
        }


def split_entry(cfg: dict, split: str) -> dict:
    try:
        entry = cfg["split"][split]
    except KeyError as exc:  # pragma: no cover - config typo
        raise KeyError(f"unknown split {split!r}; known: {sorted(cfg['split'])}") from exc
    for key in ("questions", "tables", "databases"):
        if not entry.get(key):
            raise KeyError(f"split {split!r} is missing '{key}'")
    return entry


def load_questions(split: str, cfg: dict) -> list[Record]:
    entry = split_entry(cfg, split)
    with open(entry["questions"], "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    records: list[Record] = []
    for index, item in enumerate(raw):
        question_id = item.get("question_id", index)
        records.append(
            Record(
                qid=int(question_id),
                db_id=item["db_id"],
                question=(item.get("question") or "").strip(),
                hint=(item.get("evidence") or item.get("hint") or "").strip(),
                gold_sql=(item.get("SQL") or "").strip(),
                difficulty=(item.get("difficulty") or "").strip(),
                split=split,
            )
        )
    return records


def load_tables_json(split: str, cfg: dict) -> list[dict]:
    entry = split_entry(cfg, split)
    with open(entry["tables"], "r", encoding="utf-8") as fh:
        return json.load(fh)


def db_path(split: str, db_id: str, cfg: dict) -> str:
    """Locate ``<databases>/<db_id>/<db_id>.sqlite`` (BIRD ships sqlite only)."""
    entry = split_entry(cfg, split)
    base = os.path.join(entry["databases"], db_id)
    direct = os.path.join(base, f"{db_id}.sqlite")
    if os.path.exists(direct):
        return direct
    matches = glob.glob(os.path.join(base, "*.sqlite"))
    if not matches:
        raise FileNotFoundError(f"no .sqlite under {base}")
    return matches[0]


def select_records(
    records: list[Record],
    limit: int | None = None,
    offset: int = 0,
    db_id: str | None = None,
    difficulty: str | None = None,
) -> list[Record]:
    subset = records
    if db_id:
        subset = [r for r in subset if r.db_id == db_id]
    if difficulty:
        subset = [r for r in subset if r.difficulty == difficulty]
    if offset:
        subset = subset[offset:]
    if limit is not None and limit >= 0:
        subset = subset[:limit]
    return subset


def guard_full(limit: int | None, allow_full: bool, what: str = "run") -> None:
    """Refuse unbounded runs unless the caller opted in explicitly.

    This is the hard gate behind the project rule "no full training / inference /
    evaluation on this machine".
    """
    if allow_full:
        return
    if limit is None or limit <= 0:
        raise SystemExit(
            f"refusing to {what} without a limit: pass --limit N "
            "(full runs need 8xH100 and are out of scope here) or --allow-full"
        )
    if limit > _MAX_UNGUARDED:
        raise SystemExit(
            f"refusing to {what} {limit} examples without --allow-full "
            f"(unguarded ceiling is {_MAX_UNGUARDED})"
        )
