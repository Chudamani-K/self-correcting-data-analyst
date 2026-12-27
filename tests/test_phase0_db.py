"""Smoke tests: settings load, and the read-only connection really is read-only.

Run with:  uv run pytest -q
These use Chinook, so run `uv run python -m scripts.download_data --only chinook` first.
"""

import sqlite3
from contextlib import closing

import pytest

from app.config import get_settings
from app.tools.db import DatabaseNotFoundError, connect_readonly, get_db_path, list_tables


def test_settings_load_with_defaults():
    settings = get_settings()
    assert settings.max_rows > 0
    assert settings.llm_model  # never empty


def test_chinook_has_expected_tables():
    tables = list_tables("chinook")
    for expected in ("Album", "Artist", "Customer", "Invoice", "Track"):
        assert expected in tables


def test_writes_are_blocked_by_sqlite():
    """Even a write that bypasses our validator must fail: mode=ro is enforced by SQLite."""
    with closing(connect_readonly(get_db_path("chinook"))) as conn:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM Artist")


def test_unknown_db_gives_clear_error():
    with pytest.raises(DatabaseNotFoundError):
        get_db_path("no_such_db")
