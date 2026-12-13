"""Schema items implied by the gold SQL.

Used for two things only (never for inference-time linking):

* **filtered-schema EX** -- the paper reports accuracy with the *correct* schema, i.e. the
  schema the gold query actually uses;
* the **training prompt**, where the paper combines the linked schema with the gold schema
  so the policy never fails for lack of a column while it is still learning to reason.
"""

from __future__ import annotations

from .items import SchemaItems, items_from_sql

__all__ = ["gold_link", "merge_links", "restrict_to_schema", "link_items"]


def _canonical_tables(db_entry: dict) -> dict[str, str]:
    return {table["name"].lower(): table["name"] for table in db_entry.get("tables") or []}


def _canonical_columns(db_entry: dict) -> dict[str, str]:
    out: dict[str, str] = {}
    for table in db_entry.get("tables") or []:
        for column in table.get("columns") or []:
            out[f"{table['name']}.{column['name']}".lower()] = f"{table['name']}.{column['name']}"
    return out


def gold_link(record, db_entry: dict) -> dict:
    """Link payload derived from the gold SQL."""
    items = items_from_sql(getattr(record, "gold_sql", "") or "")
    tables = _canonical_tables(db_entry)
    columns = _canonical_columns(db_entry)
    kept_tables = [tables[name] for name in tables if name in items.tables]
    kept_columns = [columns[key] for key in columns if key in items.columns]
    return {
        "mode": "gold",
        "tables": kept_tables,
        "columns": kept_columns,
        "unresolved": sorted(item for item in items.items
                             if item not in tables and item not in columns),
    }


def merge_links(*payloads: dict, mode: str = "union") -> dict:
    """Union of several link payloads (tables keep first-seen order)."""
    tables: list[str] = []
    columns: list[str] = []
    for payload in payloads:
        if not payload:
            continue
        for name in payload.get("tables") or []:
            if name not in tables:
                tables.append(name)
        for name in payload.get("columns") or []:
            if name not in columns:
                columns.append(name)
    return {"mode": mode, "tables": tables, "columns": columns}


def restrict_to_schema(payload: dict, db_entry: dict) -> dict:
    """Drop hallucinated tables/columns produced by an LLM linker."""
    tables = _canonical_tables(db_entry)
    columns = _canonical_columns(db_entry)
    kept_tables: list[str] = []
    dropped: list[str] = []
    for name in payload.get("tables") or []:
        key = str(name).strip().lower()
        if key in tables:
            if tables[key] not in kept_tables:
                kept_tables.append(tables[key])
        else:
            dropped.append(str(name))
    kept_columns: list[str] = []
    for name in payload.get("columns") or []:
        key = str(name).strip().lower().replace(" ", "")
        if key in columns:
            if columns[key] not in kept_columns:
                kept_columns.append(columns[key])
        else:
            dropped.append(str(name))
    out = dict(payload)
    out["tables"] = kept_tables
    out["columns"] = kept_columns
    out["dropped"] = dropped
    return out


def link_items(payload: dict) -> SchemaItems:
    return SchemaItems(tables={t.lower() for t in payload.get("tables") or []},
                       columns={c.lower() for c in payload.get("columns") or []})
