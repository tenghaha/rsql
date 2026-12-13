"""Render BIRD schemas as the paper's ``CREATE TABLE`` DDL block.

The prompt in appendix A.3 expects::

    CREATE TABLE Product
    (
    ProductID INTEGER primary key autoincrement,
    StandardCost REAL not null, -- Example Values: `(0.0,)`
    Name TEXT not null unique, -- Example Values: `('AWC Logo Cap',)`
    );

so every column carries an ``-- Example Values`` comment (real values sampled from the
sqlite file) and, when BIRD's ``database_description`` CSV has one, a human description.
"""

from __future__ import annotations

import re

__all__ = ["render_table", "render_ddl", "format_example_values", "ddl_table_names"]

_NUMERIC_TYPES = ("INTEGER", "REAL", "BOOLEAN")
_NUMERIC_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")
_DESCRIPTION_CHARS = 160


def _quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def format_example_values(samples: list[str], column_type: str) -> str:
    """``(`('AWC Logo Cap',)`)`` -- one python-tuple-looking literal, as in the paper."""
    if not samples:
        return ""
    rendered: list[str] = []
    for sample in samples:
        text = str(sample).strip()
        if not text:
            continue
        numeric = column_type.upper() in _NUMERIC_TYPES and _NUMERIC_RE.match(text)
        rendered.append(text if numeric else _quote(text))
    if not rendered:
        return ""
    return "`(" + ", ".join(rendered) + ",)`"


def _column_line(column: dict, indent: str = "") -> str:
    parts = [f"{indent}{column['name']} {column['type']}"]
    if column.get("primary_key"):
        parts.append("primary key")
    line = " ".join(parts)
    comments: list[str] = []
    description = (column.get("description") or "").strip()
    value_description = (column.get("value_description") or "").strip()
    if description:
        comments.append(description[:_DESCRIPTION_CHARS])
    if value_description:
        comments.append(f"values: {value_description[:_DESCRIPTION_CHARS]}")
    examples = format_example_values(column.get("samples") or [], column["type"])
    if examples:
        comments.append(f"Example Values: {examples}")
    if comments:
        line += ", -- " + "; ".join(comments)
    else:
        line += ","
    return line


def render_table(table: dict, include_descriptions: bool = True) -> str:
    lines = [f"CREATE TABLE {table['name']}", "("]
    for column in table["columns"]:
        entry = dict(column)
        if not include_descriptions:
            entry["description"] = ""
            entry["value_description"] = ""
        lines.append(_column_line(entry))
    if table.get("primary_key"):
        lines.append("primary key (" + ", ".join(table["primary_key"]) + "),")
    for fk in table.get("foreign_keys") or []:
        lines.append(
            f"foreign key ({fk['column']}) references {fk['ref_table']}({fk['ref_column']}),"
        )
    lines.append(");")
    return "\n".join(lines)


def ddl_table_names(db_entry: dict) -> list[str]:
    return [table["name"] for table in db_entry.get("tables", [])]


def render_ddl(
    db_entry: dict,
    tables: list[str] | None = None,
    include_descriptions: bool = True,
) -> str:
    """DDL for a whole database, optionally restricted to ``tables``.

    Table order follows the schema artefact so prompts are reproducible; a foreign key is
    only emitted when its target table is part of the rendered block.
    """
    available = {table["name"].lower(): table for table in db_entry.get("tables", [])}
    if tables is None:
        chosen = [table["name"] for table in db_entry.get("tables", [])]
    else:
        chosen = []
        seen: set[str] = set()
        for name in tables:
            key = str(name).strip().lower()
            if key in available and key not in seen:
                chosen.append(available[key]["name"])
                seen.add(key)
    kept = {name.lower() for name in chosen}

    blocks: list[str] = []
    for name in chosen:
        table = available[name.lower()]
        filtered = dict(table)
        filtered["foreign_keys"] = [
            fk for fk in (table.get("foreign_keys") or []) if fk["ref_table"].lower() in kept
        ]
        blocks.append(render_table(filtered, include_descriptions=include_descriptions))
    return "\n\n".join(blocks)
