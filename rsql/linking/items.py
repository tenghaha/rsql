"""Turn a SQL AST into the "schema item" set used by reward 4 (schema linking).

The paper's Figure 2 pins the definition down: for the pair

    gold: SELECT sname FROM satscores ...
    gen : SELECT school FROM satscores ...

the two sets are ``{satscores, satscores.sname, satscores.cname, satscores.NumTstTakr}`` and
``{satscores, satscores.school, satscores.sname, satscores.cname, satscores.NumTstTakr}``,
i.e. **table names plus qualified column names**, and their Jaccard is 3/5 = 0.6.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

__all__ = ["SchemaItems", "extract_items", "items_from_sql"]


@dataclass
class SchemaItems:
    tables: set[str] = field(default_factory=set)
    columns: set[str] = field(default_factory=set)

    @property
    def items(self) -> set[str]:
        return self.tables | self.columns

    def as_dict(self) -> dict:
        return {"tables": sorted(self.tables), "columns": sorted(self.columns)}

    def __len__(self) -> int:
        return len(self.items)


def _qualified(alias: str, column: str, sources: dict) -> str:
    """Resolve ``alias.column`` to ``real_table.column`` when the alias is a base table."""
    column = column.lower()
    if not alias:
        return column
    source = sources.get(alias) or sources.get(alias.lower())
    if isinstance(source, exp.Table):
        return f"{source.name.lower()}.{column}"
    return f"{alias.lower()}.{column}"


def extract_items(expression: exp.Expression) -> SchemaItems:
    """Collect tables + qualified columns from a parsed statement."""
    items = SchemaItems()
    try:
        scopes = list(traverse_scope(expression))
    except Exception:  # noqa: BLE001 - some exotic ASTs cannot be scoped
        scopes = []
        for table in expression.find_all(exp.Table):
            if table.name:
                items.tables.add(table.name.lower())
        for column in expression.find_all(exp.Column):
            items.columns.add(_qualified(column.table, column.name, {}))
        return items

    for scope in scopes:
        sources = dict(scope.sources)
        if isinstance(scope, Scope):
            for table in scope.tables:
                if table.name:
                    items.tables.add(table.name.lower())
        for column in scope.columns:
            items.columns.add(_qualified(column.table, column.name, sources))
    return items


def items_from_sql(sql: str, dialect: str = "sqlite") -> SchemaItems:
    """Best-effort extraction; returns an empty set when the SQL does not parse."""
    if not sql or not sql.strip():
        return SchemaItems()
    try:
        expression = sqlglot.parse_one(sql, read=dialect)
    except Exception:  # noqa: BLE001 - invalid SQL contributes no schema items
        return SchemaItems()
    if expression is None:
        return SchemaItems()
    return extract_items(expression)
