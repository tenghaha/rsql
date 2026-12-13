"""Schema linking for Text-to-SQL (paper: outsourced to Gemini-1.5-Pro / CHESS).

Modes, all cached on disk so training and inference never re-pay for the same question:

``llm``        OpenAI-compatible linker (default: whatever ``.env`` points at).
``heuristic``  deterministic mention matching over question+hint; no network at all.
``gold``       schema items of the gold SQL -- used for filtered-schema EX and for the
               training-time "filtered schema U gold schema" prompt.
``union``      ``llm`` or ``heuristic`` merged with ``gold`` (training default).
``none``       the full database schema.
"""

from __future__ import annotations

from .items import SchemaItems, extract_items, items_from_sql
from .link import resolve_schema, link_record

__all__ = ["SchemaItems", "extract_items", "items_from_sql", "resolve_schema", "link_record"]
