"""Tests for the execution-accuracy metric (no LLM, no network)."""

from eval.metrics import classify_sql_error, results_match


def test_row_order_ignored_without_order_by():
    assert results_match([(1,), (2,)], [(2,), (1,)], "SELECT id FROM t")


def test_row_order_matters_with_order_by():
    assert not results_match([(1,), (2,)], [(2,), (1,)], "SELECT id FROM t ORDER BY id")


def test_duplicates_count():
    # Multiset comparison: [1, 1] is not the same answer as [1].
    assert not results_match([(1,), (1,)], [(1,)], "SELECT id FROM t")


def test_numbers_normalized():
    assert results_match([(3, 0.30000000001)], [(3.0, 0.3)], "SELECT a, b FROM t")


def test_different_values_fail():
    assert not results_match([("USA",)], [("Canada",)], "SELECT country FROM t")


def test_error_categories():
    assert classify_sql_error('near "SELEC": syntax error') == "syntax_error"
    assert classify_sql_error("no such column: Foo") == "unknown_column_or_table"
    assert classify_sql_error("Query took longer than 30s") == "timeout"
    assert classify_sql_error("misuse of aggregate") == "execution_error"
