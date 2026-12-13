"""STaR-SFT data construction (section 3.3).

The paper bootstraps chain-of-thought traces with the CHASE-SQL *Divide-and-Conquer* prompt
(appendix A.3) and a strong teacher (Gemini-1.5-Pro-002):

1. ask the teacher for a full divide-and-conquer trace ending in a SQL query;
2. execute that query; if it matches the gold result, keep the whole trace;
3. otherwise retry once with the gold SQL supplied as a hint;
4. train SFT on the surviving traces.

Here the teacher is configurable: ``llm`` (the ``.env`` endpoint, same prompt) or ``mock``
(a deterministic local trace used only to exercise the pipeline offline -- it embeds the gold
SQL, so ``mock`` data must never be reported as a model result).
"""

from __future__ import annotations

import json
import os

from ..data import bird
from ..data.schema_build import db_schema, load_schema_artifact
from ..exec_sql import execute, results_equal
from ..linking.link import resolve_schema
from ..llm.client import ChatClient
from ..parsing import extract_sql
from ..prompts.templates import ADMIN_INSTRUCTIONS, STAR_PROMPT, render

__all__ = ["build_star_examples", "write_star_dataset"]

_USER_SUFFIX = "\n\nHint: the correct SQL query for this question is:\n```sql\n{GOLD}\n```\n" \
               "Now produce the full divide-and-conquer reasoning that arrives at it."


def _mock_trace(question: str, hint: str, gold_sql: str) -> str:
    """Deterministic offline stand-in for a teacher trace (never a real result)."""
    return (
        f"1. Main Question Analysis:\n- Question: {question}\n"
        f"- Hint: {hint or 'none'}\n- The query must be answered from the schema above.\n"
        "2. Sub-question decomposition:\n- Identify the projection, filters and joins.\n"
        "3. Assemble SQL:\n```sql\n" + gold_sql.strip().rstrip(";") + "\n```"
    )


def _ask_teacher(client: ChatClient | None, prompt: str, cfg: dict) -> str | None:
    if client is None:
        return None
    star_cfg = cfg.get("star") or {}
    result = client.chat(
        prompt=prompt,
        temperature=float(star_cfg.get("temperature", 0.2)),
        max_tokens=int(star_cfg.get("max_new_tokens", 1024)),
    )
    return result.content if result.ok else None


def build_star_examples(
    records,
    cfg: dict,
    teacher: str | None = None,
    client: ChatClient | None = None,
    log=print,
) -> tuple[list[dict], dict]:
    """Return ``(examples, stats)`` for STaR-SFT."""
    star_cfg = cfg.get("star") or {}
    teacher = (teacher or star_cfg.get("teacher") or "llm").lower()
    attempts = int(star_cfg.get("attempts", 2))
    timeout = float((cfg.get("executor") or {}).get("timeout_seconds", 15))
    if teacher == "llm" and (client is None or not client.available()):
        log("[star] teacher=llm unavailable (missing env); falling back to mock")
        teacher = "mock"

    payload_cache: dict[str, dict] = {}
    examples: list[dict] = []
    stats = {"attempts": {"first": 0, "hint": 0}, "kept": 0, "rejected": 0, "teacher": teacher}

    for record in records:
        if record.split not in payload_cache:
            payload_cache[record.split] = load_schema_artifact(record.split, cfg) or {}
        payload = payload_cache[record.split]
        if not payload:
            raise FileNotFoundError(f"missing schema artefact for split {record.split!r}")
        entry = db_schema(payload, record.db_id)
        ddl, _ = resolve_schema(record, entry, cfg, mode="union")
        prompt = render(
            STAR_PROMPT,
            ADMIN_INSTRUCTIONS=ADMIN_INSTRUCTIONS,
            DATABASE_SCHEMA=ddl,
            QUESTION=record.question,
            HINT=record.hint or "",
        )
        db_file = bird.db_path(record.split, record.db_id, cfg)
        gold_exec = execute(record.gold_sql, db_file, timeout=timeout)

        trace = None
        for attempt in range(max(1, attempts)):
            if teacher == "mock":
                trace = _mock_trace(record.question, record.hint, record.gold_sql)
            else:
                used_prompt = prompt if attempt == 0 else prompt + _USER_SUFFIX.replace(
                    "{GOLD}", record.gold_sql.strip()
                )
                trace = _ask_teacher(client, used_prompt, cfg)
            if not trace:
                continue
            sql, _, _ = extract_sql(trace)
            if not sql:
                continue
            candidate = execute(sql, db_file, timeout=timeout)
            if results_equal(candidate, gold_exec):
                stats["attempts"]["first" if attempt == 0 else "hint"] += 1
                examples.append(
                    {
                        "qid": record.qid,
                        "db_id": record.db_id,
                        "split": record.split,
                        "prompt": prompt,
                        "completion": trace.strip(),
                        "teacher": teacher,
                        "attempt": attempt,
                    }
                )
                break
        else:
            stats["rejected"] += 1
    stats["kept"] = len(examples)
    return examples, stats


def write_star_dataset(examples: list[dict], path: str) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for example in examples:
            fh.write(json.dumps(example, ensure_ascii=False) + "\n")
    return path
