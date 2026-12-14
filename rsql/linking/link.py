"""Link-record dispatch: one call site for "which schema does this question see?".

``mode`` comes from ``linking.mode`` and can be overridden per script (``--link-mode``):

====== ===================================================================
llm    model-based linker (see ``linking/llm.py``); needs the API env vars
heur   deterministic mention linker (offline)
gold   schema items of the gold SQL (FS-EX / training union only)
union  heuristic (or llm) merged with gold -- the training default
none   the full database schema
====== ===================================================================
"""

from __future__ import annotations

from ..data.ddl import render_ddl
from ..llm.client import ChatClient
from .cache import LinkStore
from .gold import gold_link, merge_links
from .heuristic import heuristic_link
from .llm import llm_link

__all__ = ["MODES", "link_record", "resolve_schema", "build_ddl_for_link"]

MODES = ("llm", "heuristic", "gold", "union", "none")


def _mode(cfg: dict, mode: str | None) -> str:
    chosen = (mode or (cfg.get("linking") or {}).get("mode") or "heuristic").lower()
    aliases = {"heur": "heuristic", "llm_union_gold": "union", "heuristic_union_gold": "union"}
    chosen = aliases.get(chosen, chosen)
    if chosen not in MODES:
        raise ValueError(f"unknown linking mode {chosen!r}; known: {MODES}")
    return chosen


def _tag(config_mode: str, client: ChatClient | None, cfg: dict) -> str:
    if config_mode in ("llm", "union") and client is not None and client.available():
        return client.model
    return "offline"


def _raw_link(record, db_entry: dict, cfg: dict, mode: str,
              client: ChatClient | None) -> dict:
    if mode == "none":
        return {"mode": "none", "tables": [t["name"] for t in db_entry.get("tables") or []],
                "columns": []}
    if mode == "gold":
        return gold_link(record, db_entry)
    if mode == "heuristic":
        return heuristic_link(record, db_entry, cfg)
    # llm / union
    payload = llm_link(record, db_entry, cfg, client=client)
    if payload is None:
        if mode == "llm" or (client and client.available()):
            raise RuntimeError(f"LLM linking failed for qid={record.qid}. Check API and linking.max_tokens")
        payload = heuristic_link(record, db_entry, cfg)
        payload["fallback"] = "heuristic"
    if mode == "union":
        source = payload["mode"]
        payload = merge_links(payload, gold_link(record, db_entry), mode="union")
        payload["link_source"] = source
    return payload


def link_record(record, db_entry: dict, cfg: dict, client: ChatClient | None = None,
                store: LinkStore | None = None, mode: str | None = None) -> dict:
    """Linked schema for one question, served from cache when possible."""
    chosen = _mode(cfg, mode)
    if chosen == "none":
        return _raw_link(record, db_entry, cfg, chosen, client)

    if chosen in ("union", "llm") and client is None:
        client = ChatClient(cfg)
    cache_mode = chosen
    own_store = store is None
    if store is None:
        # NB: `store or LinkStore(...)` would be wrong here -- an empty LinkStore is falsy
        # because it defines __len__, which silently threw away the caller's store.
        store = LinkStore(cfg, getattr(record, "split", ""), cache_mode,
                          tag=_tag(cache_mode, client, cfg))
    cached = store.get(record.qid)
    # Older releases could persist union (gold) entries in the heuristic cache.
    if chosen == "union" and cached:
        expected = "llm" if client and client.available() else "heuristic"
        if cached.get("link_source") != expected:
            cached = None
    if cached is not None and cached.get("mode") == chosen:
        payload = dict(cached)
        payload["cached"] = True
        return payload

    payload = _raw_link(record, db_entry, cfg, chosen, client)
    store.put(record.qid, {k: v for k, v in payload.items() if k not in ("cached",)})
    if own_store:
        # no shared store was passed in: persist now so the next process hits the cache
        store.flush()
    return payload


def build_ddl_for_link(payload: dict, db_entry: dict, cfg: dict) -> str:
    """DDL block restricted to the linked tables (and optionally columns)."""
    link_cfg = cfg.get("linking") or {}
    tables = payload.get("tables") or None
    ddl = render_ddl(
        db_entry,
        tables=tables,
        include_descriptions=bool(link_cfg.get("include_descriptions", True)),
    )
    if not ddl.strip():  # every table was dropped: fall back to the whole schema
        ddl = render_ddl(db_entry, tables=None,
                         include_descriptions=bool(link_cfg.get("include_descriptions", True)))
    return ddl


def resolve_schema(record, db_entry: dict, cfg: dict, client: ChatClient | None = None,
                   store: LinkStore | None = None, mode: str | None = None) -> tuple[str, dict]:
    """Return ``(ddl, link_payload)`` for the prompt of one question."""
    payload = link_record(record, db_entry, cfg, client=client, store=store, mode=mode)
    return build_ddl_for_link(payload, db_entry, cfg), payload
