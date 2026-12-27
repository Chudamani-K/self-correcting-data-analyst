"""Regression tests for "Show me all records from every table joined together"
(found in the real UI): duplicate column names crashed the page, the Reporter
drew a meaningless chart, and the approval check never fired."""

from app.agents.insight_reporter import report
from app.tools.charts import choose_chart
from app.tools.db import QueryResult, run_query, unique_column_names
from app.tools.query_cost import expensive_reasons

# The exact SQL the model wrote for that question.
EVERY_TABLE_SQL = """SELECT * FROM Artist a
JOIN Album al ON al.ArtistId = a.ArtistId
JOIN Track t ON t.AlbumId = al.AlbumId
LEFT JOIN Genre g ON g.GenreId = t.GenreId
JOIN InvoiceLine il ON il.TrackId = t.TrackId
JOIN Invoice i ON i.InvoiceId = il.InvoiceId
JOIN Customer c ON c.CustomerId = i.CustomerId
LEFT JOIN Employee e ON e.EmployeeId = c.SupportRepId
LEFT JOIN PlaylistTrack pt ON pt.TrackId = t.TrackId
LEFT JOIN Playlist p ON p.PlaylistId = pt.PlaylistId"""


def _r(columns, rows, truncated=False):
    return QueryResult(columns=columns, rows=rows, truncated=truncated)


# ----------------------------------------------------------------------------- 1. duplicate names

def test_duplicate_column_names_get_a_suffix():
    assert unique_column_names(["ArtistId", "Name", "ArtistId", "Name", "name"]) == \
        ["ArtistId", "Name", "ArtistId_2", "Name_2", "name_3"]


def test_select_star_join_returns_unique_columns():
    result = run_query("chinook", "SELECT * FROM Album JOIN Artist ON Album.ArtistId = Artist.ArtistId LIMIT 3",
                       max_rows=10, timeout_seconds=5)
    assert result.columns == ["AlbumId", "Title", "ArtistId", "ArtistId_2", "Name"]
    assert len(set(result.columns)) == len(result.columns)


# ----------------------------------------------------------------------------- 2. wide results

def test_wide_result_is_a_table_not_a_chart():
    columns = [f"c{i}" for i in range(10)]
    spec = choose_chart(_r(columns, [tuple(range(10)), tuple(range(10, 20))]))
    assert spec.chart_type == "table" and "raw listing" in spec.note


def test_wide_result_gets_a_raw_listing_insight_without_the_llm():
    # No LLM is patched here: if report() called it, this test would need network access.
    columns = [f"c{i}" for i in range(10)]
    out = report("show everything", _r(columns, [tuple(range(10))] * 3, truncated=True))
    assert out.chart_spec.chart_type == "table"
    assert "raw listing" in out.insight and "row limit" in out.insight and out.usage.input_tokens == 0


def test_repeated_dates_are_not_a_time_series():
    rows = [("2009-01-01", 5), ("2009-01-01", 7), ("2009-01-02", 3)]
    assert choose_chart(_r(["InvoiceDate", "Milliseconds"], rows)).chart_type != "line"


def test_bar_labels_prefer_unique_names_over_ids():
    rows = [(6, "Helena Holy", 49.62), (26, "Richard Cunningham", 47.62)]
    assert choose_chart(_r(["CustomerId", "Name", "Total"], rows)).x == "Name"


def test_bar_labels_fall_back_to_ids_when_names_repeat():
    rows = [(1, "Helena", 5.0), (2, "Helena", 4.0)]
    assert choose_chart(_r(["CustomerId", "FirstName", "Total"], rows)).x == "CustomerId"


# ----------------------------------------------------------------------------- 3. approval

def test_every_table_join_needs_approval_at_the_default_threshold():
    reasons = expensive_reasons(EVERY_TABLE_SQL, "chinook", large_table_rows=100_000)
    assert any("joins 10 tables" in r and "without any filter" in r for r in reasons)


def test_small_unfiltered_join_is_still_fine():
    sql = ("SELECT ar.Name, COUNT(*) FROM Track t JOIN Album al ON t.AlbumId = al.AlbumId "
           "JOIN Artist ar ON al.ArtistId = ar.ArtistId GROUP BY ar.Name")
    assert expensive_reasons(sql, "chinook", large_table_rows=100_000) == []


def test_filtered_wide_join_is_not_flagged_by_the_join_rule():
    sql = EVERY_TABLE_SQL + " WHERE c.Country = 'USA'"
    reasons = expensive_reasons(sql, "chinook", large_table_rows=100_000)
    assert not any("joins" in r for r in reasons)
