"""Score a stored run several ways, side by side, without changing it.

Why more than one number? The error analysis (docs/error_analysis.md) found
that most failures on the 50-question sample were not model errors:
  * our strict metric counts column order; Spider's official one doesn't
  * some gold SQL is wrong or depends on a data defect, some questions have
    two fair readings (listed in eval/data/gold_audit.json)

So every run gets four numbers:
                        all questions         excluding audited questions
    strict              (stored score)        strict_excl
    any_column_order    any_order             any_order_excl
The strict score over all questions stays the headline: it's the one that was
never adjusted by hand. The others explain it.

Re-scoring needs only the SQL stored with each result (eval/rescore.py); the
LLM is never called again, so old runs can be re-scored for free.
"""

import json
import sqlite3

from app.tools.db import QueryTimeoutError, run_query
from eval import store
from eval.dataset import SAMPLE_DIR
from eval.metrics import METRICS

AUDIT_PATH = SAMPLE_DIR / "gold_audit.json"
EVAL_MAX_ROWS = 10_000
EVAL_TIMEOUT_S = 30


def audited_ids(question_set: str) -> set[int]:
    """Question ids flagged in the gold audit, if the audit covers this question set."""
    if not AUDIT_PATH.exists():
        return set()
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    if audit["reviewed_set"] != f"spider_dev_{question_set}":
        return set()  # the fresh splits are deliberately NOT audited (see dataset.py)
    return {item["question_id"] for item in audit["questions"]}


def score_sql(db_id: str, gold_sql: str, pred_sql: str | None, metric: str) -> bool:
    """Run gold and predicted SQL and compare them with one metric."""
    if not pred_sql:
        return False
    gold = run_query(db_id, gold_sql, EVAL_MAX_ROWS, EVAL_TIMEOUT_S)
    try:
        pred = run_query(db_id, pred_sql, EVAL_MAX_ROWS, EVAL_TIMEOUT_S)
    except (sqlite3.Error, QueryTimeoutError):
        return False
    return METRICS[metric](gold.rows, pred.rows, gold_sql)


def _pct(values: list[bool]) -> float | None:
    return round(100 * sum(values) / len(values), 1) if values else None


def run_scores(run: dict) -> dict:
    """The four accuracy numbers of one run (None when a metric hasn't been computed)."""
    excluded = audited_ids(store.question_set(run))
    out = {"n_audited": len(excluded)}
    for metric, key in (("strict", "strict"), ("any_column_order", "any_order")):
        results = store.per_question(run["run_id"], metric)
        out[f"{key}_pct"] = _pct(list(results.values()))
        out[f"{key}_excl_pct"] = _pct([ok for qid, ok in results.items() if qid not in excluded])
    return out
