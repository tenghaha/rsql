"""Schema artefact building: composite keys, merging, idempotency."""

from __future__ import annotations

from rsql.config import load_config
from rsql.data.schema_build import (
    build_split_schema,
    db_schema,
    load_schema_artifact,
    merge_split_schema,
    write_split_schema,
)


def _cfg(tmp_path):
    return load_config(overrides={"paths": {"artifacts": str(tmp_path / "artifacts")}})


def test_composite_primary_key_is_flattened(tmp_path):
    """BIRD encodes composite keys as nested lists (e.g. [1, 4, [19, 20]])."""
    cfg = _cfg(tmp_path)
    payload = build_split_schema("dev", cfg, db_ids=["debit_card_specializing"],
                                 log=lambda *_: None)
    entry = db_schema(payload, "debit_card_specializing")
    keys = {name: table["primary_key"] for name, table in
            ((table["name"], table) for table in entry["tables"])}
    assert keys, entry["tables"]
    assert any(len(value) > 1 for value in keys.values()), keys


def test_partial_build_merges_instead_of_replacing(tmp_path):
    cfg = _cfg(tmp_path)
    first = build_split_schema("dev", cfg, db_ids=["california_schools"], log=lambda *_: None)
    write_split_schema(first, "dev", cfg)
    assert load_schema_artifact("dev", cfg)["stats"]["databases"] == 1

    second = build_split_schema("dev", cfg, db_ids=["financial"], log=lambda *_: None)
    merged = merge_split_schema(second, "dev", cfg, log=lambda *_: None)
    write_split_schema(merged, "dev", cfg)

    stored = load_schema_artifact("dev", cfg)
    ids = {entry["db_id"] for entry in stored["databases"]}
    assert ids == {"california_schools", "financial"}
    assert stored["stats"]["databases"] == 2
    assert stored["stats"]["columns"] == (
        first["stats"]["columns"] + second["stats"]["columns"]
    )


def test_rebuild_is_idempotent(tmp_path):
    cfg = _cfg(tmp_path)
    first = build_split_schema("dev", cfg, db_ids=["california_schools"], log=lambda *_: None)
    write_split_schema(first, "dev", cfg)
    second = build_split_schema("dev", cfg, db_ids=["california_schools"], log=lambda *_: None)
    assert first["databases"] == second["databases"]


def test_foreign_keys_resolve_to_real_tables(tmp_path):
    cfg = _cfg(tmp_path)
    payload = build_split_schema("dev", cfg, db_ids=["california_schools"], log=lambda *_: None)
    entry = db_schema(payload, "california_schools")
    names = {table["name"] for table in entry["tables"]}
    for table in entry["tables"]:
        for fk in table["foreign_keys"]:
            assert fk["ref_table"] in names
            assert fk["column"] and fk["ref_column"]


def test_missing_database_id_raises(tmp_path):
    cfg = _cfg(tmp_path)
    payload = build_split_schema("dev", cfg, db_ids=["california_schools"], log=lambda *_: None)
    try:
        db_schema(payload, "not_a_database")
    except KeyError as exc:
        assert "not_a_database" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected KeyError")
