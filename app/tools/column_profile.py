"""Data-quirk notes and join paths for the schema summary.

The error analysis (docs/error_analysis.md) found real model errors where the
Writer couldn't see a property of the DATA, only of the schema:
  * numbers stored as TEXT, with a placeholder string such as 'null' in a few
    rows (sorting or casting them gives silly answers)
  * values with leading or trailing spaces (' APG' never equals 'APG')
  * multi-step join paths through badly named columns (it joined two id
    columns that only looked related)

Three example values per column rarely show these: the quirk is often in a
few rows only. So this module measures them with small SQL queries.

Rules:
  * It is GENERIC: the same checks run on every column of every database.
    There is no hint written for one database or one question.
  * Notes state FACTS about the data, not instructions ("6 rows hold 'null'",
    not "exclude 'null'"). The Writer decides what to do with them.
  * It is cheap: one GROUP BY query per column, over at most SAMPLE_ROWS
    rows, and the result is cached with the rest of the schema.
"""

import re
from collections import deque
from sqlite3 import Connection

SAMPLE_ROWS = 50_000          # profile at most this many rows per column (big tables)
MAX_DISTINCT = 5_000          # distinct values classified per column
MAX_OTHER_VALUES = 3          # non-numeric values listed for a numbers-as-text column
NUMERIC_SHARE = 0.5           # "numbers stored as text" if at least half the text values are numbers
MAX_JOIN_PATHS = 12           # keep the prompt small on schemas with many tables
MAX_PATH_HOPS = 3
# Strings commonly used for "missing". Deliberately NOT 'NA'/'Nan': those are
# also real values (Namibia's code, a first name) - checked on Spider dev.
PLACEHOLDERS = {"null", "none", "n/a", ""}

_NUMBER = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)$")


def _q(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _text_repr(value: str) -> str:
    return repr(value if len(value) <= 20 else value[:20] + "...")


def _counts(values: list[tuple[str, int]]) -> str:
    return ", ".join(f"{_text_repr(v)} ({n} rows)" for v, n in values[:MAX_OTHER_VALUES])


def profile_column(conn: Connection, table: str, column: str) -> list[str]:
    """Facts about one column's text values that example values tend to hide."""
    # Distinct text values with their counts, most frequent first. Classifying
    # them in Python (a regex) is simpler to read than doing it in SQL.
    rows = conn.execute(
        f"SELECT v, COUNT(*) FROM (SELECT {_q(column)} AS v FROM {_q(table)} LIMIT {SAMPLE_ROWS}) "
        f"WHERE typeof(v) = 'text' GROUP BY v ORDER BY COUNT(*) DESC LIMIT {MAX_DISTINCT}").fetchall()
    n_text = sum(n for _, n in rows)
    if not n_text:
        return []
    notes = []

    padded = [(v, n) for v, n in rows if v != v.strip()]
    if padded:
        notes.append(f"{sum(n for _, n in padded)} of {n_text} values have leading/trailing spaces, "
                     f"e.g. {_text_repr(min(v for v, _ in padded))}")  # min(): same example every run

    numeric = sum(n for v, n in rows if _NUMBER.match(v.strip()))
    if numeric and numeric >= NUMERIC_SHARE * n_text:
        others = [(v, n) for v, n in rows if not _NUMBER.match(v.strip())]
        notes.append("numbers stored as text" + (f"; non-numbers: {_counts(others)}" if others else ""))
    else:
        missing = [(v, n) for v, n in rows if v.strip().lower() in PLACEHOLDERS]
        if missing:
            notes.append(f"placeholder values: {_counts(missing)}")
    return notes


def join_paths(tables: list) -> list[str]:
    """Shortest foreign-key path between every pair of tables that has NO direct FK.

    Direct FKs are already printed under each table; what the Writer gets wrong
    is the multi-step path, e.g.
      car_names -> car_makers: car_names.Model = model_list.Model, model_list.Maker = car_makers.Id
    `tables` are TableInfo objects (only the tables shown in the summary).
    """
    by_lower = {t.name.lower(): t.name for t in tables}
    edges: dict[str, list[tuple[str, str]]] = {t.name: [] for t in tables}
    for t in tables:
        for fk in t.foreign_keys:
            other = by_lower.get(fk.ref_table.lower())
            if other is None or other == t.name:
                continue  # FK to a table not shown, or a self-reference
            condition = f"{t.name}.{fk.column} = {other}.{fk.ref_column}"
            edges[t.name].append((other, condition))
            edges[other].append((t.name, condition))

    names = [t.name for t in tables]
    lines = []
    for i, start in enumerate(names):
        for end in names[i + 1:]:
            path = _shortest_path(edges, start, end)
            if path and 2 <= len(path) <= MAX_PATH_HOPS:
                lines.append(f"{start} -> {end}: " + ", ".join(path))
    lines.sort(key=len)
    return lines[:MAX_JOIN_PATHS]


def _shortest_path(edges: dict, start: str, end: str) -> list[str] | None:
    """Breadth-first search; returns the join conditions along the path."""
    queue = deque([(start, [])])
    visited = {start}
    while queue:
        node, conditions = queue.popleft()
        if node == end:
            return conditions
        for neighbour, condition in edges[node]:
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append((neighbour, conditions + [condition]))
    return None
