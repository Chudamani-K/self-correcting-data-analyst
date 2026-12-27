"""Execution accuracy: does the predicted SQL return the same result as the gold SQL?

Why execution accuracy and not "exact match" of SQL strings?
  Many different queries are correct: `COUNT(*)` vs `COUNT(id)`, different
  aliases, JOIN order, a subquery instead of a JOIN ... String matching would
  mark these wrong. Comparing RESULTS rewards what the user cares about.

Known weaknesses:
  * False positives: a wrong query can return the right rows by luck
    (e.g. on a tiny table). The Spider "test-suite" metric fixes this by running
    on many database variants; that's out of scope here.
  * False negatives: an extra column (e.g. returning name AND count when only
    name was asked) counts as wrong. We accept that, as Spider does.
  * Row order only matters when the gold query has ORDER BY.

No LLM is used here, on purpose: SQL correctness must be checked
deterministically, never by an LLM judge.
"""

import re
from collections import Counter
from itertools import permutations
from typing import Any

from app.tools.db import classify_db_error

_ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)


def _normalize_value(value: Any) -> Any:
    """Make equal-looking values compare equal: 3.0 == 3, 0.1+0.2 == 0.3."""
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        return round(value, 4)
    if isinstance(value, bytes):
        return value.hex()
    return value


def _normalize_rows(rows: list[tuple]) -> list[tuple]:
    return [tuple(_normalize_value(v) for v in row) for row in rows]


def results_match(gold_rows: list[tuple], pred_rows: list[tuple], gold_sql: str) -> bool:
    """True if both results contain the same rows.

    Ordered comparison if the gold SQL sorts (ORDER BY), otherwise compare as
    multisets (Counter), so row order is ignored but duplicates still count.
    """
    gold, pred = _normalize_rows(gold_rows), _normalize_rows(pred_rows)
    if _ORDER_BY.search(gold_sql):
        return gold == pred
    return Counter(gold) == Counter(pred)


MAX_PERMUTED_COLUMNS = 6  # 6! = 720 orders to try; wider results use column signatures


def results_match_any_column_order(gold_rows: list[tuple], pred_rows: list[tuple], gold_sql: str) -> bool:
    """Like results_match, but the columns may come in any order.

    This is how the official Spider evaluator compares results: "SELECT name,
    country" and "SELECT country, name" are the same answer. Our strict metric
    (results_match) counts them as different, which marked a correct answer
    wrong in the error analysis (docs/error_analysis.md, q459).

    How: try every order of the predicted columns. For results wider than
    MAX_PERMUTED_COLUMNS, pair each gold column with the predicted column that
    holds the same multiset of values (its "signature") instead.
    """
    if results_match(gold_rows, pred_rows, gold_sql):
        return True
    if not gold_rows or not pred_rows:
        return False  # one side empty and the strict check already failed
    width = len(gold_rows[0])
    if width != len(pred_rows[0]):
        return False
    if width <= MAX_PERMUTED_COLUMNS:
        return any(results_match(gold_rows, _reorder(pred_rows, order), gold_sql)
                   for order in permutations(range(width)))
    order = _match_columns_by_signature(gold_rows, pred_rows)
    return order is not None and results_match(gold_rows, _reorder(pred_rows, order), gold_sql)


def _reorder(rows: list[tuple], order: tuple[int, ...]) -> list[tuple]:
    return [tuple(row[i] for i in order) for row in rows]


def _match_columns_by_signature(gold_rows: list[tuple], pred_rows: list[tuple]) -> tuple[int, ...] | None:
    """For each gold column, the index of an unused predicted column with the same values."""
    def signature(rows: list[tuple], i: int) -> Counter:
        return Counter(_normalize_value(row[i]) for row in rows)

    unused = list(range(len(pred_rows[0])))
    order = []
    for g in range(len(gold_rows[0])):
        wanted = signature(gold_rows, g)
        match = next((p for p in unused if signature(pred_rows, p) == wanted), None)
        if match is None:
            return None
        unused.remove(match)
        order.append(match)
    return tuple(order)


# Metric names stored with re-scored results (eval_rescores.metric).
METRICS = {
    "strict": results_match,                          # the original metric (stored in eval_results)
    "any_column_order": results_match_any_column_order,  # Spider's official rule for columns
}


# The eval uses the same error categories as the Executor/Debugger agent.
classify_sql_error = classify_db_error
