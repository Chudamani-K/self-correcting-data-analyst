"""Plausibility heuristics of the Executor/Debugger (no LLM)."""

from app.agents.executor_debugger import check_plausibility
from app.schemas import ColumnInfo, SchemaSummary, TableInfo
from app.tools.db import QueryResult

SUMMARY = SchemaSummary(db_id="d", total_tables=1, tables=[
    TableInfo(name="orders", row_count=10, columns=[ColumnInfo(name="id")])])


def _result(columns, rows):
    return QueryResult(columns=columns, rows=rows, truncated=False)


def test_normal_result_passes():
    assert check_plausibility(_result(["country", "revenue"], [("US", 10.5)]), SUMMARY) is None


def test_negative_revenue_flagged():
    assert "negative" in check_plausibility(_result(["revenue"], [(-5,)]), SUMMARY)


def test_row_explosion_flagged():
    rows = [(i,) for i in range(11)]  # more rows than the largest table (10)
    assert "join" in check_plausibility(_result(["id"], rows), SUMMARY)


def test_all_null_row_flagged():
    assert "NULL" in check_plausibility(_result(["avg_price"], [(None,)]), SUMMARY)


def test_absurd_magnitude_flagged():
    assert "large" in check_plausibility(_result(["total"], [(1e15,)]), SUMMARY)
