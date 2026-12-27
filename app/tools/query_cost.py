"""Decide whether a query is "expensive" and needs a human's approval first.

Two signals, both cheap to compute BEFORE running the query:

1. EXPLAIN QUERY PLAN (SQLite's own plan, which doesn't run the query).
   A line like "SCAN Track" means a full table scan (no index used). That's
   fine on small tables, so we only flag it when the table is large.
   ("SEARCH Track USING INDEX ..." means an index is used: cheap.)

2. sqlglot structure: a join of several tables with no WHERE filter at all
   processes every row combination the join produces. We flag it when the
   joined tables are large together, OR when it joins MANY_TABLES or more
   tables, whatever their size: each extra one-to-many join multiplies the
   rows (Track x InvoiceLine x PlaylistTrack ...), so the result can explode
   even on a small database.

Row counts come from the database itself (COUNT(*), cached), not from the
schema summary: the summary may hold only the tables retrieval picked, and a
table missing from it used to count as 0 rows, hiding the risk.

Both thresholds come from config (`large_table_rows`), so they can be lowered
to trigger approvals on the small Chinook database.

Limitations: SQLite's plan has no row estimates
like PostgreSQL's EXPLAIN, so this is a heuristic, not a cost model. It
can flag harmless queries (false positives); the human just approves them.
"""

import logging
import re
import sqlite3
from contextlib import closing
from functools import lru_cache

import sqlglot
from sqlglot import exp

from app.tools.db import connect_readonly, get_db_path

logger = logging.getLogger(__name__)

MANY_TABLES = 5  # an unfiltered join of this many tables is always worth a confirmation

_SCAN = re.compile(r"\bSCAN (?:TABLE )?(\w+)", re.IGNORECASE)


def explain_plan(db_id: str, sql: str) -> list[str]:
    """SQLite's query plan, one line per step (the 'detail' column)."""
    with closing(connect_readonly(get_db_path(db_id))) as conn:
        rows = conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
    return [row[-1] for row in rows]


@lru_cache(maxsize=1024)
def table_row_count(db_id: str, table: str) -> int:
    """Rows in one table (0 if it doesn't exist; the Executor reports that).
    Cached: the databases are read-only, so counts never change."""
    safe_name = table.replace('"', "")
    try:
        with closing(connect_readonly(get_db_path(db_id))) as conn:
            return conn.execute(f'SELECT COUNT(*) FROM "{safe_name}"').fetchone()[0]
    except sqlite3.Error:
        return 0


def expensive_reasons(sql: str, db_id: str, large_table_rows: int) -> list[str]:
    """Reasons why this query is expensive. An empty list means "run it"."""
    reasons = []

    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.ParseError:
        return []  # the Executor will report the syntax error
    table_nodes = list(tree.find_all(exp.Table))
    # The plan names tables by their ALIAS ("SCAN t" for "FROM Track t"),
    # so map alias -> real table name.
    alias_to_table = {t.alias_or_name.lower(): t.name for t in table_nodes}
    row_counts = {t.name.lower(): table_row_count(db_id, t.name) for t in table_nodes}

    # 1. Full scans of large tables, according to SQLite's plan.
    try:
        plan = explain_plan(db_id, sql)
    except sqlite3.Error:
        plan = []  # if EXPLAIN fails, the Executor will report the real error
    for line in plan:
        match = _SCAN.search(line)
        if match and "USING" not in line.upper():  # "USING ... INDEX" = not a full scan
            table = alias_to_table.get(match.group(1).lower(), match.group(1))
            rows = row_counts.get(table.lower(), 0)
            if rows >= large_table_rows:
                reasons.append(f"full scan of the large table {table} ({rows:,} rows)")

    # 2. Multi-table join without any filter.
    tables = {t.name.lower() for t in table_nodes}
    has_filter = tree.find(exp.Where) is not None
    joined_rows = sum(row_counts.get(name, 0) for name in tables)
    if len(tables) >= 3 and not has_filter and (joined_rows >= large_table_rows or len(tables) >= MANY_TABLES):
        reasons.append(f"joins {len(tables)} tables ({joined_rows:,} rows in total) without any filter")

    if reasons:
        logger.info("Query flagged as expensive", extra={"reasons": reasons})
    return sorted(set(reasons))
