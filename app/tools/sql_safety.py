"""SQL safety layer: only one read-only SELECT gets through, with a row LIMIT.

Defence in depth: there are two independent barriers.
  1. This module (sqlglot): parse the SQL into a syntax tree and reject anything
     that isn't exactly one SELECT. It catches problems early, with a clear message
     the Debugger can act on.
  2. SQLite `mode=ro` (app/tools/db.py): even if something slipped past (1),
     the database itself refuses writes.
Plus the timeout in `run_query` against queries that would run forever.

Why parse instead of a regex like `sql.startswith("SELECT")`?
  A regex is fooled by `SELECT 1; DROP TABLE x`, by comments, or by a
  `WITH ... DELETE`. A real parser sees the statement structure.
"""

import sqlglot
from pydantic import BaseModel
from sqlglot import exp

# Statement types that are allowed at the top of the tree.
# Union/Intersect/Except are "SELECT ... UNION SELECT ...".
_ALLOWED_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except)

# Node types that must not appear ANYWHERE in the tree (e.g. inside a CTE).
# exp.Command covers statements sqlglot doesn't model in detail (PRAGMA, ATTACH, VACUUM ...).
_FORBIDDEN_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop,
                    exp.Alter, exp.Command, exp.TruncateTable)


class ValidationResult(BaseModel):
    ok: bool
    sql: str | None = None       # the SQL to run (with LIMIT added) when ok
    category: str | None = None  # 'syntax_error' or 'unsafe' when not ok
    message: str | None = None


def validate_and_limit(sql: str, max_rows: int) -> ValidationResult:
    """Check that `sql` is a single SELECT and make sure it has a LIMIT.

    We add `LIMIT max_rows + 1` (not max_rows) when the query has no LIMIT,
    so the executor can tell "exactly max_rows rows" apart from "more than that, truncated".
    """
    try:
        statements = [s for s in sqlglot.parse(sql, read="sqlite") if s is not None]
    except sqlglot.errors.ParseError as error:
        # First line of sqlglot's message is enough for the Debugger.
        return ValidationResult(ok=False, category="syntax_error", message=str(error).splitlines()[0])

    if len(statements) != 1:
        return ValidationResult(ok=False, category="unsafe",
                                message=f"Expected exactly one statement, got {len(statements)}.")
    tree = statements[0]

    if not isinstance(tree, _ALLOWED_ROOTS):
        return ValidationResult(ok=False, category="unsafe",
                                message=f"Only SELECT queries are allowed, got {tree.key.upper()}.")
    forbidden = next(iter(tree.find_all(*_FORBIDDEN_NODES)), None)
    if forbidden is not None:
        return ValidationResult(ok=False, category="unsafe",
                                message=f"Statement contains a forbidden {forbidden.key.upper()} part.")

    if tree.args.get("limit") is None:
        tree = tree.limit(max_rows + 1)
    return ValidationResult(ok=True, sql=tree.sql(dialect="sqlite"))
