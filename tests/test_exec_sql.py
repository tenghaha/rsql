"""Read-only execution, value normalisation and execution accuracy."""

from __future__ import annotations

from rsql.exec_sql import execute, is_read_only_sql, normalize_value, results_equal


def test_read_only_guard_accepts_selects():
    for sql in (
        "SELECT 1",
        "SELECT a FROM t WHERE a > 1 ORDER BY a LIMIT 3",
        "SELECT 1 UNION SELECT 2",
        "WITH x AS (SELECT 1) SELECT * FROM x",
    ):
        allowed, reason = is_read_only_sql(sql)
        assert allowed, (sql, reason)


def test_read_only_guard_rejects_writes_and_multi_statement():
    for sql in (
        "INSERT INTO t VALUES (1)",
        "UPDATE t SET a = 1",
        "DROP TABLE t",
        "CREATE TABLE t (a INT)",
        "PRAGMA table_info(t)",
        "ATTACH DATABASE 'x' AS y",
        "SELECT 1; SELECT 2",
        "SELECT * FROM t FOR UPDATE",
    ):
        allowed, _ = is_read_only_sql(sql)
        assert not allowed, sql


def test_execute_returns_rows(sqlite_path):
    result = execute("SELECT COUNT(*) FROM schools", sqlite_path, timeout=10)
    assert result.ok and len(result.rows) == 1
    assert isinstance(result.rows[0][0], int)


def test_execute_reports_errors(sqlite_path):
    result = execute("SELECT missing_column FROM schools", sqlite_path, timeout=10)
    assert not result.ok
    assert result.error


def test_execute_blocks_writes(sqlite_path):
    result = execute("DELETE FROM schools", sqlite_path, timeout=10)
    assert not result.ok and result.blocked


def test_missing_database_is_an_error_not_a_create(cfg):
    from rsql import paths

    missing = paths.resolve("models/does_not_exist.sqlite")
    result = execute("SELECT 1", missing, timeout=5)
    assert not result.ok
    assert (result.error or "").startswith("connect")
    assert not __import__("os").path.exists(missing)


def test_value_normalisation():
    assert normalize_value(1) == normalize_value(1.0) == ("num", 1.0)
    assert normalize_value(" 1.0000004 ") == ("num", 1.0)
    assert normalize_value(" Alameda ") == ("str", "Alameda")
    assert normalize_value(None) == ("null",)
    assert normalize_value(True) == ("num", 1.0)


def test_results_equal_multiset_vs_set(sqlite_path):
    duplicated = execute("SELECT 1 UNION ALL SELECT 1", sqlite_path, timeout=5)
    single = execute("SELECT 1", sqlite_path, timeout=5)
    assert duplicated.ok and single.ok
    assert not results_equal(duplicated, single, mode="multiset")
    assert results_equal(duplicated, single, mode="set")


def test_results_equal_row_order_insensitive(sqlite_path):
    left = execute("SELECT 1 UNION ALL SELECT 2", sqlite_path, timeout=5)
    right = execute("SELECT 2 UNION ALL SELECT 1", sqlite_path, timeout=5)
    assert results_equal(left, right)


def test_results_equal_ignores_column_names(sqlite_path):
    left = execute("SELECT 1 AS a", sqlite_path, timeout=5)
    right = execute("SELECT 1 AS b", sqlite_path, timeout=5)
    assert results_equal(left, right)


def test_gold_matches_itself(first_record, sqlite_path):
    result = execute(first_record.gold_sql, sqlite_path, timeout=10)
    assert result.ok, result.error
    assert results_equal(result, result)
