"""Schema linking: gold items, the offline linker, and cache behaviour."""

from __future__ import annotations

from rsql.linking.cache import LinkStore
from rsql.linking.gold import gold_link, merge_links, restrict_to_schema
from rsql.linking.heuristic import heuristic_link, split_name_terms
from rsql.linking.items import items_from_sql
from rsql.linking.link import build_ddl_for_link, link_record, resolve_schema


def test_split_name_terms():
    # "count" / "id" are stopword-ish (too common to discriminate), single letters dropped
    assert split_name_terms("Free Meal Count (K-12)") == {"free", "meal", "12"}
    assert split_name_terms("satscores") == {"satscores"}
    assert split_name_terms("CustomerID") == {"customer"}
    # CamelCase acronym runs get split too: Num|Tst|Takr
    assert split_name_terms("NumTstTakr") == {"num", "tst", "takr"}


def test_gold_link_matches_gold_schema(first_record, db_entry):
    payload = gold_link(first_record, db_entry)
    assert payload["mode"] == "gold"
    assert payload["tables"], payload
    items = items_from_sql(first_record.gold_sql)
    for table in items.tables:
        if table in {t["name"].lower() for t in db_entry["tables"]}:
            assert table in {t.lower() for t in payload["tables"]}


def test_heuristic_link_selects_the_gold_table(first_record, db_entry):
    payload = heuristic_link(first_record, db_entry, {"linking": {}})
    assert payload["mode"] == "heuristic"
    assert payload["tables"], payload
    gold_tables = items_from_sql(first_record.gold_sql).tables
    canonical = {t["name"].lower() for t in db_entry["tables"]}
    expected = gold_tables & canonical
    assert expected, "gold query uses no table of this database?"
    assert expected <= {t.lower() for t in payload["tables"]}, payload["table_scores"]


def test_heuristic_link_respects_max_tables(first_record, db_entry):
    payload = heuristic_link(first_record, db_entry, {"linking": {"max_tables": 1}})
    assert len(payload["tables"]) <= 1


def test_heuristic_link_mentions_columns(first_record, db_entry):
    payload = heuristic_link(first_record, db_entry, {"linking": {}})
    assert payload["columns"], payload
    assert all("." in column for column in payload["columns"])


def test_restrict_to_schema_drops_hallucinations(db_entry):
    table = db_entry["tables"][0]["name"]
    column = db_entry["tables"][0]["columns"][0]["name"]
    payload = {"tables": [table, "ghost_table"],
               "columns": [f"{table}.{column}", f"{table}.ghost_col", "nope.x"]}
    restricted = restrict_to_schema(payload, db_entry)
    assert restricted["tables"] == [table]
    assert restricted["columns"] == [f"{table}.{column}"]
    assert "ghost_table" in restricted["dropped"]


def test_merge_links_keeps_order_and_dedupes():
    merged = merge_links({"tables": ["a", "b"]}, {"tables": ["b", "c"], "columns": ["b.x"]})
    assert merged["tables"] == ["a", "b", "c"]
    assert merged["columns"] == ["b.x"]


def test_link_store_roundtrip(cfg):
    store = LinkStore(cfg, "dev", "heuristic", tag="offline")
    store.put(1, {"tables": ["t"], "columns": []})
    assert store.get(1)["tables"] == ["t"]
    assert store.get(999) is None
    path = store.flush()
    assert path and __import__("os").path.exists(path)
    reloaded = LinkStore(cfg, "dev", "heuristic", tag="offline")
    assert reloaded.get(1)["tables"] == ["t"]


def test_link_record_uses_cache(cfg, first_record, db_entry):
    payload = link_record(first_record, db_entry, cfg, mode="heuristic")
    assert payload["tables"]
    again = link_record(first_record, db_entry, cfg, mode="heuristic")
    assert again.get("cached") is True


def test_link_record_uses_the_store_it_is_given(cfg, first_record, db_entry):
    """Regression: an empty LinkStore is falsy (it defines __len__), so `store or ...`
    used to silently discard the caller's store and never cache anything."""
    store = LinkStore(cfg, "dev", "heuristic", tag="given")
    link_record(first_record, db_entry, cfg, store=store, mode="heuristic")
    assert len(store) == 1
    assert store.get(first_record.qid) is not None


def test_resolve_schema_returns_ddl(cfg, first_record, db_entry):
    ddl, payload = resolve_schema(first_record, db_entry, cfg, mode="heuristic")
    assert "CREATE TABLE" in ddl
    for table in payload["tables"]:
        assert f"CREATE TABLE {table}" in ddl


def test_build_ddl_falls_back_when_link_is_empty(cfg, db_entry):
    ddl = build_ddl_for_link({"tables": ["ghost"]}, db_entry, cfg)
    assert ddl.count("CREATE TABLE") == len(db_entry["tables"])
