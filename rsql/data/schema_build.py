"""Build a self-contained schema artefact for one BIRD split.

Sources merged per database:

* ``*_tables.json`` -- table names, column names, declared types, primary keys, FKs;
* ``<db>/database_description/<table>.csv`` -- human column descriptions and value notes;
* the sqlite file itself -- a handful of real values per column (the paper's
  ``-- Example Values: `(...)` `` DDL comments).

The artefact is deterministic (same BIRD files -> byte-identical JSON) and is the only
input the prompt renderer and the schema linker need, so nothing downstream has to touch
``D:/JEV/BIRD`` again.
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import os

from ..exec_sql import read_only_connect
from . import bird

__all__ = [
    "build_split_schema",
    "merge_split_schema",
    "write_split_schema",
    "load_schema_artifact",
    "schema_artifact_path",
    "db_schema",
    "column_map",
]

_TYPE_MAP = (
    ("int", "INTEGER"),
    ("real", "REAL"),
    ("double", "REAL"),
    ("float", "REAL"),
    ("num", "REAL"),
    ("decimal", "REAL"),
    ("bool", "BOOLEAN"),
    ("date", "DATE"),
    ("time", "DATE"),
    ("text", "TEXT"),
    ("char", "TEXT"),
    ("string", "TEXT"),
    ("blob", "BLOB"),
)


def artifact_dir(cfg: dict) -> str:
    return os.path.join(cfg["paths"]["artifacts"], "schema")


def schema_artifact_path(split: str, cfg: dict) -> str:
    return os.path.join(artifact_dir(cfg), f"{split}.json")


def _norm_type(raw: str | None) -> str:
    text = (raw or "").strip().lower()
    for needle, mapped in _TYPE_MAP:
        if needle in text:
            return mapped
    return (raw or "TEXT").strip().upper() or "TEXT"


def _read_description_csv(path: str) -> dict[str, dict]:
    """``original_column_name`` -> {description, value_description, data_format}."""
    out: dict[str, dict] = {}
    if not os.path.exists(path):
        return out
    try:
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                original = (row.get("original_column_name") or "").strip()
                if not original:
                    continue
                out[original.lower()] = {
                    "description": (row.get("column_description") or "").strip(),
                    "value_description": (row.get("value_description") or "").strip(),
                    "data_format": (row.get("data_format") or "").strip(),
                }
    except Exception:  # noqa: BLE001 - a broken CSV must not break schema building
        return out
    return out


def _describe_dir(split: str, db_id: str, cfg: dict) -> str:
    entry = bird.split_entry(cfg, split)
    return os.path.join(entry["databases"], db_id, "database_description")


def _table_csv_path(split: str, db_id: str, table: str, cfg: dict) -> str | None:
    base = _describe_dir(split, db_id, cfg)
    if not os.path.isdir(base):
        return None
    direct = os.path.join(base, f"{table}.csv")
    if os.path.exists(direct):
        return direct
    lowered = {name.lower(): name for name in os.listdir(base)}
    hit = lowered.get(f"{table}.csv".lower())
    return os.path.join(base, hit) if hit else None


def _sample_values(
    db_file: str,
    table: str,
    columns: list[str],
    scan_rows: int,
    sample_values: int,
    max_chars: int,
) -> tuple[dict[str, list[str]], int]:
    """Read up to ``scan_rows`` rows and keep a few distinct values per column."""
    samples: dict[str, list[str]] = {name: [] for name in columns}
    seen: dict[str, set[str]] = {name: set() for name in columns}
    scanned = 0
    try:
        conn = read_only_connect(db_file)
    except Exception:  # noqa: BLE001 - missing database
        return samples, scanned
    try:
        quoted = ", ".join('"' + c.replace('"', '""') + '"' for c in columns)
        query = f'SELECT {quoted} FROM "{table.replace(chr(34), chr(34) * 2)}" LIMIT {int(scan_rows)}'
        rows = conn.execute(query).fetchall()
        scanned = len(rows)
        for row in rows:
            for name, value in zip(columns, row):
                if value is None or len(samples[name]) >= sample_values:
                    continue
                text = str(value).strip()
                if not text or text in seen[name]:
                    continue
                seen[name].add(text)
                samples[name].append(text[:max_chars])
    except Exception:  # noqa: BLE001 - unreadable table/view
        pass
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
    return samples, scanned


def _build_database(split: str, tables_entry: dict, cfg: dict) -> dict:
    db_id = tables_entry["db_id"]
    schema_cfg = cfg.get("schema") or {}
    scan_rows = int(schema_cfg.get("sample_scan_rows", 200))
    sample_values = int(schema_cfg.get("sample_values", 3))
    max_chars = int(schema_cfg.get("max_sample_chars", 120))

    table_names = tables_entry.get("table_names_original") or tables_entry["table_names"]
    human_names = tables_entry.get("table_names") or table_names
    columns_raw = tables_entry["column_names_original"]
    types_raw = tables_entry.get("column_types") or []

    db_file = bird.db_path(split, db_id, cfg)

    # table_idx -> [column ...]
    per_table: dict[int, list[dict]] = {i: [] for i in range(len(table_names))}
    for col_index, (table_index, col_name) in enumerate(columns_raw):
        if table_index < 0 or col_index == 0:
            continue  # index 0 is the ["*", "*"] sentinel in BIRD/Spider tables.json
        col_type = _norm_type(types_raw[col_index] if col_index < len(types_raw) else None)
        per_table[table_index].append(
            {"name": str(col_name).strip(), "type": col_type, "index": col_index}
        )

    # BIRD/Spider encode primary keys as a flat list of column indices, except for
    # composite keys, which appear as nested lists (e.g. financial: [1, 5, [19, 20]]).
    pk_indices: set[int] = set()
    for item in tables_entry.get("primary_keys") or []:
        if isinstance(item, (list, tuple)):
            pk_indices.update(int(x) for x in item)
        else:
            pk_indices.add(int(item))
    fk_pairs = [(int(a), int(b)) for a, b in (tables_entry.get("foreign_keys") or [])]

    def locate(col_index: int) -> tuple[str, str] | None:
        if col_index >= len(columns_raw):
            return None
        table_index, col_name = columns_raw[col_index]
        if table_index < 0:
            return None
        return str(table_names[table_index]).strip(), str(col_name).strip()

    out_tables: list[dict] = []
    for table_index, table_name in enumerate(table_names):
        table_name = str(table_name).strip()
        columns = per_table[table_index]
        if not columns:
            continue
        csv_path = _table_csv_path(split, db_id, table_name, cfg)
        descriptions = _read_description_csv(csv_path) if csv_path else {}
        samples, scanned = _sample_values(
            db_file, table_name, [c["name"] for c in columns], scan_rows, sample_values, max_chars
        )

        column_entries: list[dict] = []
        for column in columns:
            info = descriptions.get(column["name"].lower(), {})
            column_entries.append(
                {
                    "name": column["name"],
                    "type": column["type"],
                    "primary_key": column["index"] in pk_indices,
                    "description": info.get("description", ""),
                    "value_description": info.get("value_description", ""),
                    "samples": samples.get(column["name"], []),
                }
            )

        fks: list[dict] = []
        for child_index, parent_index in fk_pairs:
            child = locate(child_index)
            parent = locate(parent_index)
            if not child or not parent or child[0] != table_name:
                continue
            fks.append({"column": child[1], "ref_table": parent[0], "ref_column": parent[1]})

        out_tables.append(
            {
                "name": table_name,
                "name_human": str(human_names[table_index]).strip(),
                "primary_key": [c["name"] for c in column_entries if c["primary_key"]],
                "foreign_keys": fks,
                "columns": column_entries,
                "sample_scanned": scanned,
            }
        )

    return {"db_id": db_id, "tables": out_tables}


def build_split_schema(
    split: str,
    cfg: dict,
    db_ids: list[str] | None = None,
    log=print,
) -> dict:
    """Build (but do not write) the schema artefact for ``split``."""
    entries = bird.load_tables_json(split, cfg)
    wanted = set(db_ids) if db_ids else None
    databases: list[dict] = []
    for index, entry in enumerate(entries, start=1):
        if wanted is not None and entry["db_id"] not in wanted:
            continue
        databases.append(_build_database(split, entry, cfg))
        if len(databases) % 10 == 0:
            log(f"  [{split}] {len(databases)}/{len(entries)} databases")
    stats = {
        "databases": len(databases),
        "tables": sum(len(d["tables"]) for d in databases),
        "columns": sum(len(t["columns"]) for d in databases for t in d["tables"]),
    }
    return {
        "dataset": "BIRD",
        "split": split,
        "source_questions": (cfg["split"][split]["questions"]),
        "generated": _dt.datetime.now().isoformat(timespec="seconds"),
        "stats": stats,
        "databases": databases,
    }


def merge_split_schema(payload: dict, split: str, cfg: dict, log=print) -> dict:
    """Upsert ``payload``'s databases into the existing artefact (non-destructive).

    A partial build (``--limit``/``--db``) must never shrink a full artefact: smoke runs build
    one or two databases, and the next evaluation of another question would then fail with
    "db_id not in schema artefact". So partial builds merge; a full build replaces.
    """
    existing = load_schema_artifact(split, cfg)
    if not existing:
        return payload
    by_id = {entry["db_id"]: entry for entry in existing.get("databases") or []}
    for entry in payload.get("databases") or []:
        by_id[entry["db_id"]] = entry
    merged = dict(existing)
    merged["generated"] = _dt.datetime.now().isoformat(timespec="seconds")
    merged["databases"] = list(by_id.values())
    merged["stats"] = {
        "databases": len(merged["databases"]),
        "tables": sum(len(d["tables"]) for d in merged["databases"]),
        "columns": sum(len(t["columns"]) for d in merged["databases"] for t in d["tables"]),
    }
    log(f"  merged {len(payload.get('databases') or [])} databases into the existing "
        f"artefact -> {merged['stats']['databases']} total")
    return merged


def write_split_schema(payload: dict, split: str, cfg: dict) -> str:
    path = schema_artifact_path(split, cfg)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    return path


def load_schema_artifact(split: str, cfg: dict) -> dict | None:
    path = schema_artifact_path(split, cfg)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def db_schema(payload: dict, db_id: str) -> dict:
    for entry in payload.get("databases", []):
        if entry["db_id"] == db_id:
            return entry
    raise KeyError(f"{db_id} not in schema artefact")


def column_map(table: dict) -> dict[str, dict]:
    return {column["name"].lower(): column for column in table["columns"]}
