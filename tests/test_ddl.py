"""DDL rendering for the paper's ``CREATE TABLE`` blocks."""

from __future__ import annotations

from rsql.data.ddl import format_example_values, render_ddl, render_table


def test_example_values_quoting():
    assert format_example_values(["AWC Logo Cap"], "TEXT") == "`('AWC Logo Cap',)`"
    assert format_example_values(["12.0278"], "REAL") == "`(12.0278,)`"
    # SQL escaping: one literal quote becomes '' inside the string, i.e. four quotes total
    assert format_example_values(["'"], "TEXT") == "`('''',)`"
    assert format_example_values(["01"], "TEXT") == "`('01',)`"
    assert format_example_values(["01"], "INTEGER") == "`(01,)`"
    assert format_example_values([], "TEXT") == ""


def test_render_table_shape(db_entry):
    table = db_entry["tables"][0]
    ddl = render_table(table)
    assert ddl.startswith(f"CREATE TABLE {table['name']}")
    assert ddl.rstrip().endswith(");")
    assert "-- Example Values:" in ddl
    assert "\n(\n" in ddl


def test_primary_key_and_foreign_key_lines(db_entry):
    ddl = render_ddl(db_entry)
    assert "primary key (" in ddl
    has_fk = any(table.get("foreign_keys") for table in db_entry["tables"])
    if has_fk:
        assert "foreign key (" in ddl and " references " in ddl


def test_render_ddl_with_table_filter(db_entry):
    names = [table["name"] for table in db_entry["tables"]]
    assert len(names) >= 2
    ddl = render_ddl(db_entry, tables=[names[0], "does_not_exist"])
    assert f"CREATE TABLE {names[0]}" in ddl
    assert "does_not_exist" not in ddl
    assert f"CREATE TABLE {names[1]}" not in ddl


def test_foreign_keys_only_point_inside_the_block(db_entry):
    """A filtered block must not reference a table that was filtered out."""
    names = [table["name"] for table in db_entry["tables"]]
    ddl = render_ddl(db_entry, tables=[names[0]])
    for line in ddl.splitlines():
        if "references " in line:
            target = line.split("references ", 1)[1].split("(")[0]
            assert target == names[0], line


def test_descriptions_can_be_disabled(db_entry):
    with_desc = render_ddl(db_entry, include_descriptions=True)
    without = render_ddl(db_entry, include_descriptions=False)
    assert "-- Example Values:" in without
    assert len(without) <= len(with_desc)


def test_unknown_columns_do_not_crash(db_entry):
    table = dict(db_entry["tables"][0])
    table["columns"] = table["columns"] + [{"name": "ghost", "type": "TEXT",
                                            "description": "", "samples": []}]
    assert "ghost TEXT" in render_table(table)


def test_prompt_ddl_round_trips_special_names():
    import sqlite3

    table = {"name": "meal data", "primary_key": ["County Name"], "columns": [
        {"name": "County Name", "type": "TEXT", "primary_key": True},
        {"name": "Enrollment (K-12)", "type": "REAL", "samples": ["12"]},
    ]}
    db = sqlite3.connect(":memory:")
    try:
        db.execute(render_table(table))
        db.execute("SELECT `Enrollment (K-12)` FROM `meal data`")
        db.execute(render_table({"name": "other", "columns": table["columns"][1:]}))
    finally:
        db.close()
