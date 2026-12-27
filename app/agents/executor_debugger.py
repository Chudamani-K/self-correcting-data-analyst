"""Agent 3: Executor/Debugger.

Two jobs, one responsibility ("did the query work, and if not, why?"):

1. `execute()`: deterministic, no LLM.
   validate (sqlglot) -> run read-only with LIMIT + timeout -> plausibility checks.
   Every outcome gets a category:
     ok                       the result looks fine
     unsafe                   not a single SELECT (blocked before running)
     syntax_error             the SQL doesn't parse or SQLite rejects its syntax
     unknown_column_or_table  a name that doesn't exist in the schema
     timeout                  ran longer than the limit
     execution_error          any other database error
     empty_result             ran fine but returned no rows
     implausible_result       ran fine but the numbers look wrong (see below)

2. `diagnose()`: one LLM call that explains a failure and writes a concrete
   fix instruction for the Writer. For unknown names we also pass the closest
   real names (difflib), so the fix is grounded in the schema.

Plausibility heuristics, kept few and simple:
  * negative values in money/count-like columns (revenue, price, total, count ...)
  * absurd magnitude (abs value > 1e12)
  * row explosion: more result rows than the largest table has, which almost
    always means a join on the wrong key (a fan-out / cartesian product)
  * a single row that is entirely NULL (e.g. AVG over nothing), which is an
    "empty result in disguise"
"""

import difflib
import logging
import re
import sqlite3

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app.config import get_settings
from app.llm import invoke_structured
from app.schemas import Diagnosis, SchemaSummary, SqlAttempt, TokenUsage
from app.tools.db import QueryResult, QueryTimeoutError, classify_db_error, run_query
from app.tools.sql_safety import validate_and_limit

logger = logging.getLogger(__name__)

# Categories that mean "the query ran, but the answer is suspicious".
SOFT_FAILURES = {"empty_result", "implausible_result"}

_NON_NEGATIVE_HINTS = re.compile(r"revenue|price|amount|total|count|quantity|qty|sales|cost|salary|age",
                                 re.IGNORECASE)
_ABSURD = 1e12


class ExecutionOutcome(BaseModel):
    attempt: SqlAttempt
    result: QueryResult | None = None  # set when the query ran


def check_plausibility(result: QueryResult, summary: SchemaSummary) -> str | None:
    """Return a short reason if the result looks wrong, else None."""
    if not result.rows:
        return None  # emptiness is handled separately
    if len(result.rows) == 1 and all(v is None for v in result.rows[0]):
        return "the query returned a single row where every value is NULL"

    largest_table = max((t.row_count for t in summary.tables), default=0)
    if largest_table and len(result.rows) > largest_table:
        return (f"the result has {len(result.rows)}+ rows, more than the largest table "
                f"({largest_table} rows): probably a join on the wrong key")

    for col_index, column in enumerate(result.columns):
        values = [row[col_index] for row in result.rows if isinstance(row[col_index], (int, float))]
        if any(abs(v) > _ABSURD for v in values):
            return f"column '{column}' has an absurdly large value"
        if _NON_NEGATIVE_HINTS.search(column) and any(v < 0 for v in values):
            return f"column '{column}' should not be negative but has negative values"
    return None


def execute(sql: str, db_id: str, summary: SchemaSummary) -> ExecutionOutcome:
    """Validate and run one SQL attempt, and classify what happened."""
    settings = get_settings()
    checked = validate_and_limit(sql, settings.max_rows)
    if not checked.ok:
        return ExecutionOutcome(attempt=SqlAttempt(sql=sql, category=checked.category, error=checked.message))

    try:
        result = run_query(db_id, checked.sql, settings.max_rows, settings.query_timeout_seconds)
    except QueryTimeoutError as error:
        return ExecutionOutcome(attempt=SqlAttempt(sql=sql, category="timeout", error=str(error)))
    except sqlite3.Error as error:
        return ExecutionOutcome(attempt=SqlAttempt(sql=sql, category=classify_db_error(str(error)),
                                                   error=str(error)))

    row_count = len(result.rows)
    if row_count == 0:
        category, error = "empty_result", "The query returned no rows."
    elif reason := check_plausibility(result, summary):
        category, error = "implausible_result", reason
    else:
        category, error = "ok", None
    logger.info("Executed SQL", extra={"category": category, "rows": row_count})
    return ExecutionOutcome(attempt=SqlAttempt(sql=sql, category=category, error=error, row_count=row_count),
                            result=result)


# ---------------------------------------------------------------------------
# Diagnosis (LLM)
# ---------------------------------------------------------------------------

DEBUGGER_PROMPT = """You are a SQL debugging assistant for SQLite.
A query written to answer a user's question failed. Explain the problem and give
ONE concrete fix instruction that names the exact tables, columns, join keys or
values to use. Use only names from the schema. Do not write the full query.

NEVER change the meaning of the user's question: keep every filter value the
user asked for (years, names, categories, thresholds). If the result is empty
or NULL only because the data contains no matching rows, say that the query
is correct and instruct to return the same query unchanged."""


def _close_name_hints(error: str | None, summary: SchemaSummary) -> str:
    """For 'no such column: X' errors, list the most similar real names."""
    match = re.search(r"no such (?:column|table): ([\w.\"]+)", error or "", re.IGNORECASE)
    if not match:
        return ""
    wrong = match.group(1).strip('"').split(".")[-1]
    names = [t.name for t in summary.tables] + [f"{t.name}.{c.name}" for t in summary.tables for c in t.columns]
    close = difflib.get_close_matches(wrong, names, n=5, cutoff=0.5) or \
        difflib.get_close_matches(wrong, [n.split(".")[-1] for n in names], n=5, cutoff=0.5)
    return f"\nNames in the schema similar to '{wrong}': {', '.join(close)}" if close else ""


class DiagnoseResult(BaseModel):
    diagnosis: Diagnosis
    usage: TokenUsage = TokenUsage()


def diagnose(question: str, attempt: SqlAttempt, summary: SchemaSummary) -> DiagnoseResult:
    """Ask the LLM why the attempt failed and how to fix it.

    If the LLM call fails, fall back to a generic instruction built from the
    category, so the loop can still continue.
    """
    user = (f"Schema:\n{summary.to_prompt_text()}\n\nQuestion: {question}\n\n"
            f"Failed query:\n{attempt.sql}\n\nFailure category: {attempt.category}\n"
            f"Details: {attempt.error}{_close_name_hints(attempt.error, summary)}")
    result = invoke_structured(Diagnosis, [SystemMessage(DEBUGGER_PROMPT), HumanMessage(user)])
    if result.parsed is not None:
        diagnosis: Diagnosis = result.parsed
        diagnosis.category = attempt.category  # trust our classification, not the LLM's echo
        return DiagnoseResult(diagnosis=diagnosis, usage=result.usage)

    fallback = Diagnosis(category=attempt.category, explanation=attempt.error or attempt.category,
                         fix_instruction="Re-check table and column names, join keys and filter values "
                                         "against the schema and example values.")
    return DiagnoseResult(diagnosis=fallback, usage=result.usage)
