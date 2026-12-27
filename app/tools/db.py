"""Read-only access to the target analytics databases (Chinook, Spider DBs).

Finds a database by its `db_id`, opens it read-only and runs queries with a
row cap and a timeout. SQL validation (sqlglot) lives in sql_safety.py.

Read-only is enforced by SQLite itself, not by our code:
  We open the file through a URI like  file:/path/to/db.sqlite?mode=ro
  With mode=ro, ANY write (INSERT, DROP, CREATE ...) fails inside SQLite with
  "attempt to write a readonly database". This is our last line of defence:
  even if a bad statement slipped past validation, it could not change data.
"""

import logging
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.config import get_settings

logger = logging.getLogger(__name__)


class DatabaseNotFoundError(Exception):
    """Raised when a db_id doesn't match any downloaded database."""


class QueryTimeoutError(Exception):
    """Raised when a query runs longer than the allowed time."""


class QueryResult(BaseModel):
    """Rows returned by a query, capped at `max_rows`."""

    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool  # True if the query had more rows than max_rows


def get_db_path(db_id: str) -> Path:
    """Map a db_id to its SQLite file.

    Lookup order:
      1. data/dbs/<db_id>/<db_id>.sqlite        (our own DBs, e.g. chinook)
      2. data/raw/spider/database/<db_id>/<db_id>.sqlite   (Spider DBs)
    Spider uses exactly this folder convention, so we reuse it for our own DBs.
    """
    settings = get_settings()
    candidates = [
        settings.dbs_dir / db_id / f"{db_id}.sqlite",
        settings.spider_dir / "database" / db_id / f"{db_id}.sqlite",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise DatabaseNotFoundError(
        f"Database '{db_id}' not found. Did you run `uv run python -m scripts.download_data`? "
        f"Looked in: {', '.join(str(p) for p in candidates)}"
    )


def list_databases() -> list[str]:
    """Every db_id that get_db_path() can find: our own DBs first, then Spider's."""
    settings = get_settings()
    found = []
    for root in (settings.dbs_dir, settings.spider_dir / "database"):
        if root.exists():
            found += sorted(p.name for p in root.iterdir() if (p / f"{p.name}.sqlite").exists())
    return list(dict.fromkeys(found))  # drop duplicates, keep order


def connect_readonly(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite file in read-only mode.

    `check_same_thread=False` lets FastAPI use the connection from a
    worker thread; we still open a fresh connection per query, so no sharing.
    """
    # as_uri() gives "file:///D:/..." which handles Windows paths and spaces correctly.
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    # Some Spider databases contain text that isn't valid UTF-8. By default
    # sqlite3 raises an error on such rows; we replace bad bytes instead.
    conn.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
    logger.debug("Opened read-only connection", extra={"db_path": str(db_path)})
    return conn


def list_tables(db_id: str) -> list[str]:
    """Return the user tables of a database (skips SQLite's internal tables)."""
    # Note: `with sqlite3.connect(...) as conn` does NOT close the connection
    # (it only commits/rolls back). `closing()` really closes it, which matters
    # on Windows, where an open handle keeps the file locked.
    with closing(connect_readonly(get_db_path(db_id))) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
    return [row[0] for row in rows]


def get_schema_ddl(db_id: str) -> str:
    """The raw CREATE TABLE statements of a database, as stored by SQLite.

    This is what the one-shot baseline sees. It's complete but noisy: no sample
    values, and long for big schemas. The Schema Explorer replaces it
    with a compact, question-focused summary.
    """
    with closing(connect_readonly(get_db_path(db_id))) as conn:
        rows = conn.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL ORDER BY name"
        ).fetchall()
    return "\n\n".join(row[0].strip() + ";" for row in rows)


def unique_column_names(names: list[str]) -> list[str]:
    """Make column names unique: ["Name", "Name"] -> ["Name", "Name_2"].

    `SELECT *` over a join repeats names (ArtistId, Name, ...). SQLite allows
    that, but pandas/pyarrow, dict-based code and the LLM can't tell the
    columns apart, so we rename at the source and everything downstream
    (charts, facts, API, UI) sees the same unique names.
    """
    seen: dict[str, int] = {}
    unique = []
    for name in names:
        key = name.lower()  # SQLite names are case-insensitive
        seen[key] = seen.get(key, 0) + 1
        unique.append(name if seen[key] == 1 else f"{name}_{seen[key]}")
    return unique


def run_query(db_id: str, sql: str, max_rows: int, timeout_seconds: float) -> QueryResult:
    """Execute SQL on a read-only connection with a row cap and a time limit.

    Timeout: sqlite3 has no "query timeout" option. Instead we register a
    progress handler that SQLite calls every N virtual-machine steps; if the
    deadline has passed it returns non-zero, which makes SQLite abort the query
    with "interrupted". Cheap and works on every OS (no threads or signals).

    Row cap: we fetch max_rows + 1 rows. If we got the extra one, the result
    was truncated. We never load a huge result into memory.

    Callers run sqlglot validation before this (SELECT only, one statement).
    Note: callers must handle sqlite3.Error for bad SQL.
    """
    deadline = time.monotonic() + timeout_seconds

    def abort_if_too_slow() -> int:
        return 1 if time.monotonic() > deadline else 0

    with closing(connect_readonly(get_db_path(db_id))) as conn:
        conn.set_progress_handler(abort_if_too_slow, 10_000)
        try:
            cursor = conn.execute(sql)
            rows = cursor.fetchmany(max_rows + 1)
        except sqlite3.OperationalError as error:
            if "interrupted" in str(error):
                raise QueryTimeoutError(f"Query took longer than {timeout_seconds}s") from error
            raise
        columns = unique_column_names([d[0] for d in cursor.description or []])

    truncated = len(rows) > max_rows
    return QueryResult(columns=columns, rows=[tuple(r) for r in rows[:max_rows]], truncated=truncated)


def classify_db_error(message: str) -> str:
    """Map a SQLite (or timeout) error message to a failure category.

    Shared by the Executor/Debugger agent and the eval, so the eval's failure
    breakdown uses exactly the categories the agent can act on.
    """
    text = message.lower()
    if "syntax error" in text or "incomplete input" in text:
        return "syntax_error"
    if "no such column" in text or "no such table" in text or "ambiguous column" in text:
        return "unknown_column_or_table"
    if "took longer" in text:
        return "timeout"
    return "execution_error"
