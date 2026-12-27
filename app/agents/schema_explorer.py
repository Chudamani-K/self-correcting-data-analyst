"""Agent 1: Schema Explorer.

Job: give the Query Writer exactly the schema context it needs, and no more.

Two steps:
  1. INSPECT (deterministic, no LLM): read every table's columns, primary and
     foreign keys, row count, and a few real example values per column,
     straight from SQLite (PRAGMA statements + small SELECTs).
  2. SELECT (retrieval, only for large schemas): if the database has more
     tables than `schema_retrieval_min_tables`, ask the Chroma index for the
     top-k tables most similar to the question, then add their direct
     foreign-key neighbours so the Writer can still build the joins.

Why example values? Many one-shot failures are value mismatches
('Dog' vs 'dog', 'USA' vs 'United States') or wrong join keys. Seeing three real
values per column fixes a lot of that, for a few hundred tokens.

Inspection uses no LLM: deterministic code is free, fast and can't hallucinate.
"""

import logging
from contextlib import closing
from functools import lru_cache

from app.config import get_settings
from app.rag.schema_index import retrieve_tables
from app.schemas import ColumnInfo, ForeignKey, SchemaSummary, TableInfo
from app.tools.column_profile import join_paths, profile_column
from app.tools.db import connect_readonly, get_db_path, list_tables

logger = logging.getLogger(__name__)

EXAMPLES_PER_COLUMN = 3
MAX_EXAMPLE_CHARS = 40


def _quote(identifier: str) -> str:
    """Quote a table/column name for SQL ("Order Items" -> "\"Order Items\"")."""
    return '"' + identifier.replace('"', '""') + '"'


def _format_example(value) -> str:
    if isinstance(value, str):
        short = value if len(value) <= MAX_EXAMPLE_CHARS else value[:MAX_EXAMPLE_CHARS] + "..."
        return repr(short)  # quotes make it obvious the column holds text
    return str(value)


@lru_cache(maxsize=64)
def inspect_database(db_id: str) -> tuple[TableInfo, ...]:
    """Read the structure of every table. Cached: databases are read-only, so
    the result never changes during a run. (Returns a tuple so the cached
    value can't be modified by a caller by accident.)"""
    tables = []
    with closing(connect_readonly(get_db_path(db_id))) as conn:
        for name in list_tables(db_id):
            q = _quote(name)
            # PRAGMA table_info rows: (cid, name, type, notnull, default, pk)
            columns = []
            for _, col_name, col_type, _, _, pk in conn.execute(f"PRAGMA table_info({q})"):
                values = conn.execute(
                    f"SELECT DISTINCT {_quote(col_name)} FROM {q} "
                    f"WHERE {_quote(col_name)} IS NOT NULL LIMIT {EXAMPLES_PER_COLUMN}"
                ).fetchall()
                columns.append(ColumnInfo(name=col_name, type=col_type or "", primary_key=pk > 0,
                                          examples=[_format_example(v[0]) for v in values],
                                          notes=profile_column(conn, name, col_name)))
            # PRAGMA foreign_key_list rows: (id, seq, table, from, to, ...)
            fks = [ForeignKey(column=row[3], ref_table=row[2], ref_column=row[4] or "?")
                   for row in conn.execute(f"PRAGMA foreign_key_list({q})")]
            row_count = conn.execute(f"SELECT COUNT(*) FROM {q}").fetchone()[0]
            tables.append(TableInfo(name=name, row_count=row_count, columns=columns, foreign_keys=fks))
    logger.info("Inspected database", extra={"db_id": db_id, "tables": len(tables)})
    return tuple(tables)


def _add_fk_neighbours(selected: list[str], all_tables: tuple[TableInfo, ...]) -> list[str]:
    """Add tables directly linked by a foreign key to any selected table.
    Without this, retrieval could return 'orders' and 'products' but drop the
    'order_items' bridge table the join needs."""
    # Names compared in lower case: Spider's FK definitions don't always match
    # the table name's capitalisation.
    chosen = {name.lower() for name in selected}
    # Every table that a chosen table points to.
    referenced_by_chosen = {fk.ref_table.lower()
                            for t in all_tables if t.name.lower() in chosen
                            for fk in t.foreign_keys}

    neighbours = []
    for table in all_tables:
        name = table.name.lower()
        if name in chosen:
            continue
        points_to_chosen = any(fk.ref_table.lower() in chosen for fk in table.foreign_keys)
        if points_to_chosen or name in referenced_by_chosen:
            neighbours.append(table.name)
    return list(selected) + neighbours


def _without_notes(tables) -> list[TableInfo]:
    """The tables exactly as before profiling existed (for profile=False)."""
    return [t.model_copy(update={"columns": [c.model_copy(update={"notes": []}) for c in t.columns]})
            for t in tables]


def explore(question: str, db_id: str, force_retrieval: bool = False,
            profile: bool | None = None) -> SchemaSummary:
    """Build the SchemaSummary for one question.

    `force_retrieval=True` is used by the retrieval evaluation to test the
    retriever even on small Spider schemas.
    `profile`: add data-quirk notes and join paths (app/tools/column_profile.py).
    None = the `schema_profile` setting. The eval passes it explicitly, so the
    old configs keep producing exactly the summary they were measured with.
    """
    settings = get_settings()
    summary = _select_tables(question, db_id, force_retrieval)
    if profile is None:
        profile = settings.schema_profile
    if profile:
        return summary.model_copy(update={"join_paths": join_paths(summary.tables)})
    return summary.model_copy(update={"tables": _without_notes(summary.tables)})


def _select_tables(question: str, db_id: str, force_retrieval: bool) -> SchemaSummary:
    settings = get_settings()
    all_tables = inspect_database(db_id)

    if len(all_tables) <= settings.schema_retrieval_min_tables and not force_retrieval:
        return SchemaSummary(db_id=db_id, tables=list(all_tables), total_tables=len(all_tables))

    top = retrieve_tables(question, db_id, all_tables, k=settings.schema_top_k)
    names = _add_fk_neighbours(top, all_tables)
    by_name = {t.name: t for t in all_tables}
    logger.info("Retrieved tables", extra={"db_id": db_id, "top_k": top, "with_neighbours": names})
    return SchemaSummary(db_id=db_id, tables=[by_name[n] for n in names],
                         total_tables=len(all_tables), retrieved=True)
