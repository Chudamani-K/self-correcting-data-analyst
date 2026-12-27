"""The SQL validator must let exactly one read-only SELECT through."""

import pytest

from app.tools.sql_safety import validate_and_limit


@pytest.mark.parametrize("sql", [
    "SELECT name FROM singer",
    "WITH x AS (SELECT 1 AS a) SELECT a FROM x",
    "SELECT a FROM t UNION SELECT b FROM u",
    "SELECT count(*) FROM t WHERE x IN (SELECT y FROM u)",
])
def test_selects_are_allowed(sql):
    assert validate_and_limit(sql, max_rows=100).ok


@pytest.mark.parametrize("sql", [
    "DELETE FROM singer",
    "DROP TABLE singer",
    "UPDATE singer SET name = 'x'",
    "INSERT INTO singer VALUES (1)",
    "SELECT 1; DROP TABLE singer",          # stacked statements
    "PRAGMA table_info(singer)",
    "ATTACH DATABASE 'other.db' AS other",
    "CREATE TABLE x (a INT)",
])
def test_writes_and_multiple_statements_are_rejected(sql):
    result = validate_and_limit(sql, max_rows=100)
    assert not result.ok
    assert result.category == "unsafe"


def test_syntax_error_is_reported():
    result = validate_and_limit("SELECT name FROM WHERE", max_rows=100)
    assert not result.ok and result.category == "syntax_error"


def test_limit_added_when_missing():
    assert "LIMIT 101" in validate_and_limit("SELECT name FROM singer", max_rows=100).sql


def test_existing_limit_kept():
    assert "LIMIT 5" in validate_and_limit("SELECT name FROM singer LIMIT 5", max_rows=100).sql
