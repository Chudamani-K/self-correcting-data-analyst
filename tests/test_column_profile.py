"""Data-quirk notes and join paths. No LLM.

Unit tests use a tiny in-memory SQLite table, so they say exactly what each
rule does. A few checks run on real databases to show the notes are correct
there too (the Spider ones are skipped if Spider isn't downloaded).
"""

import sqlite3

import pytest

from app.agents.schema_explorer import explore
from app.config import get_settings
from app.schemas import ForeignKey, TableInfo
from app.tools.column_profile import join_paths, profile_column

needs_spider = pytest.mark.skipif(not (get_settings().spider_dir / "database").exists(),
                                  reason="Spider not downloaded")


@pytest.fixture
def conn():
    c = sqlite3.connect(":memory:")
    c.execute("CREATE TABLE t (clean INTEGER, padded TEXT, hp TEXT, name TEXT, code TEXT, ids TEXT)")
    rows = [(1, " APG", "130", "Ann", "NA", "2016-0001"),
            (2, "CVO ", "null", "", "US", "2016-0002"),
            (3, "ABC", "95", "Bob", "FR", "2017-0003"),
            (4, "XYZ", "100", "None", "DE", "2017-0004")]
    c.executemany("INSERT INTO t VALUES (?,?,?,?,?,?)", rows)
    return c


def test_integer_column_has_no_notes(conn):
    assert profile_column(conn, "t", "clean") == []


def test_leading_and_trailing_spaces_are_counted(conn):
    assert profile_column(conn, "t", "padded") == ["2 of 4 values have leading/trailing spaces, e.g. ' APG'"]


def test_numbers_stored_as_text_list_the_non_numbers(conn):
    assert profile_column(conn, "t", "hp") == ["numbers stored as text; non-numbers: 'null' (1 rows)"]


def test_placeholders_in_ordinary_text(conn):
    note = profile_column(conn, "t", "name")
    assert note and note[0].startswith("placeholder values:") and "''" in note[0] and "'None'" in note[0]


def test_real_values_that_look_like_placeholders_are_left_alone(conn):
    assert profile_column(conn, "t", "code") == []  # 'NA' is Namibia, not "missing"


def test_dashed_ids_are_not_numbers(conn):
    assert profile_column(conn, "t", "ids") == []


def _table(name, fks=()):
    return TableInfo(name=name, row_count=1, columns=[],
                     foreign_keys=[ForeignKey(column=c, ref_table=t, ref_column=r) for c, t, r in fks])


def test_join_paths_only_for_tables_without_a_direct_fk():
    tables = [_table("a"), _table("b", [("a_id", "a", "id")]), _table("c", [("b_id", "b", "id")])]
    assert join_paths(tables) == ["a -> c: b.a_id = a.id, c.b_id = b.id"]


def test_join_paths_ignore_self_references_and_unshown_tables():
    tables = [_table("emp", [("boss", "emp", "id"), ("dept", "dept_not_shown", "id")])]
    assert join_paths(tables) == []


def test_profile_off_gives_the_original_summary():
    """The old eval configs must keep getting exactly the text they were measured with."""
    text = explore("How many tracks?", "chinook", profile=False).to_prompt_text()
    assert "note:" not in text and "Join paths" not in text


def test_chinook_profile():
    from app.agents.schema_explorer import inspect_database
    invoice = next(t for t in inspect_database("chinook") if t.name == "Invoice")
    city = next(c for c in invoice.columns if c.name == "BillingCity")
    assert city.notes == ["7 of 412 values have leading/trailing spaces, e.g. 'Edinburgh '"]

    # Chinook has 11 tables, so the summary is a retrieved subset that depends on the question.
    summary = explore("Which artist has the most tracks?", "chinook", profile=True)
    # The path between Track and Artist goes through Album (direction depends on table order).
    assert any("Track.AlbumId = Album.AlbumId" in p and "Album.ArtistId = Artist.ArtistId" in p
               and p.count("=") == 2 for p in summary.join_paths)


@needs_spider
def test_spider_quirks_from_the_error_analysis_are_now_visible():
    car = explore("x", "car_1", profile=True)
    hp = next(c for t in car.tables for c in t.columns if c.name == "Horsepower")
    assert hp.notes == ["numbers stored as text; non-numbers: 'null' (6 rows)"]
    assert ("car_makers -> car_names: model_list.Maker = car_makers.Id, car_names.Model = model_list.Model"
            in car.join_paths)
    flights = explore("x", "flight_2", profile=True).to_prompt_text()
    assert "1200 of 1200 values have leading/trailing spaces, e.g. ' AAF'" in flights
