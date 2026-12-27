"""The execution layer's own limits (the second line of defence after sql_safety).

The validator adds a LIMIT only when the query has none, so a model that writes
"LIMIT 100000" passes validation. These tests show run_query still caps the rows,
stops slow queries, and can't load SQLite extensions.
"""

import sqlite3

import pytest

from app.tools.db import QueryTimeoutError, run_query
from app.tools.sql_safety import validate_and_limit

# A recursive CTE that counts to 50 million: valid read-only SQL, but slow.
SLOW_SQL = ("WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 50000000) "
            "SELECT COUNT(*) FROM n")


def test_a_large_limit_written_by_the_model_is_still_capped():
    sql = validate_and_limit("SELECT TrackId FROM Track LIMIT 100000", max_rows=100).sql
    result = run_query("chinook", sql, max_rows=100, timeout_seconds=10)
    assert len(result.rows) == 100 and result.truncated


def test_small_results_are_not_marked_truncated():
    result = run_query("chinook", "SELECT GenreId FROM Genre LIMIT 5", max_rows=100, timeout_seconds=10)
    assert len(result.rows) == 5 and not result.truncated


def test_slow_query_is_stopped_by_the_timeout():
    sql = validate_and_limit(SLOW_SQL, max_rows=100).sql  # passes validation: it IS a SELECT
    with pytest.raises(QueryTimeoutError):
        run_query("chinook", sql, max_rows=100, timeout_seconds=0.2)


def test_extensions_cannot_be_loaded():
    # sqlglot sees an ordinary function call, so the database must refuse it.
    with pytest.raises(sqlite3.OperationalError):
        run_query("chinook", "SELECT load_extension('evil')", max_rows=10, timeout_seconds=5)
