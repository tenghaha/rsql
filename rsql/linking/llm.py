"""LLM schema linker (the paper's Gemini-1.5-Pro step).

Two-stage to keep tokens (and failure modes) small:

1. ``heuristic`` picks a shortlist of at most ``shortlist_factor * max_tables`` tables;
2. the model sees only that shortlist's DDL and returns a JSON table/column selection.

Anything the model invents is dropped (:func:`restrict_to_schema`); if the answer is empty
or unparsable the caller falls back to the heuristic payload, so this mode can never make
the pipeline worse than offline linking -- only better.
"""

from __future__ import annotations

from ..data.ddl import render_ddl
from ..llm.client import ChatClient, extract_json
from ..prompts.templates import PROMPT_VERSION, SCHEMA_LINK_PROMPT, render
from .gold import merge_links, restrict_to_schema
from .heuristic import heuristic_link

__all__ = ["llm_link", "shortlist_tables"]


def shortlist_tables(record, db_entry: dict, cfg: dict) -> list[str]:
    link_cfg = cfg.get("linking") or {}
    max_tables = int(link_cfg.get("max_tables", 8))
    factor = int(link_cfg.get("shortlist_factor", 3))
    payload = heuristic_link(record, db_entry, cfg)
    names = payload.get("tables") or []
    limit = max(max_tables * factor, max_tables)
    if not names:
        names = [table["name"] for table in db_entry.get("tables") or []][:limit]
    return names[:limit]


def llm_link(record, db_entry: dict, cfg: dict, client: ChatClient | None = None) -> dict | None:
    link_cfg = cfg.get("linking") or {}
    max_tokens = int(link_cfg.get("max_tokens", 700))
    client = client or ChatClient(cfg)
    if not client.available():
        return None

    shortlist = shortlist_tables(record, db_entry, cfg)
    schema_ddl = render_ddl(db_entry, tables=shortlist)
    prompt = render(
        SCHEMA_LINK_PROMPT,
        DATABASE_SCHEMA=schema_ddl,
        QUESTION=getattr(record, "question", "") or "",
        HINT=getattr(record, "hint", "") or "",
    )
    result = client.chat(prompt=prompt, temperature=0.0, max_tokens=max_tokens)
    if not result.ok:
        return None
    payload = extract_json(result.content)
    if not isinstance(payload, dict):
        return None
    tables = payload.get("tables")
    if isinstance(tables, str):
        tables = [tables]
    columns = payload.get("columns")
    if isinstance(columns, str):
        columns = [columns]
    if not isinstance(tables, list) or not tables:
        return None

    restricted = restrict_to_schema({"tables": tables, "columns": columns or []}, db_entry)
    if not restricted["tables"]:
        return None
    restricted.update(
        {
            "mode": "llm",
            "model": client.model,
            "prompt_version": PROMPT_VERSION,
            "shortlist": shortlist,
            "chat_seconds": round(result.seconds, 3),
            "usage": result.usage,
        }
    )
    if link_cfg.get("union_with_heuristic", True):
        restricted = merge_links(restricted, heuristic_link(record, db_entry, cfg), mode="llm")
        restricted["model"] = client.model
    return restricted
