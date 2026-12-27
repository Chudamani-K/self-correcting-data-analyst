"""Print eval results from SQLite.

    uv run python -m eval.report              # all runs, newest first
    uv run python -m eval.report --failures   # also list wrong questions of the latest run
"""

import argparse
import sqlite3
from contextlib import closing

from app.config import get_settings
from eval import store
from eval.scores import run_scores


def _fmt(value: float | None) -> str:
    return "" if value is None else f"{value:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--failures", action="store_true", help="show failed questions of the latest run")
    args = parser.parse_args()

    runs = store.run_summaries()
    if not runs:
        print("No eval runs yet. Run: uv run python -m eval.run_eval --config baseline --n 50")
        return

    # acc % = strict (stored); any-ord = columns in any order (Spider's rule);
    # excl = strict score without the questions in eval/data/gold_audit.json.
    header = f"{'run_id':<13} {'config':<10} {'set':<10} {'model':<26} {'done':>7} {'acc %':>6} {'any-ord':>7} " \
             f"{'excl':>6} {'1st %':>6} {'retries':>7} {'lat s':>6} {'tokens':>7} {'$/q':>8}"
    print(header)
    print("-" * len(header))
    for r in runs:
        extra = run_scores(r)
        print(f"{r['run_id']:<13} {r['config']:<10} {r['question_set']:<10} {r['model'][-26:]:<26} "
              f"{r['answered']:>3}/{r['planned']:<3} {r['accuracy_pct'] or 0:>6.1f} "
              f"{_fmt(extra['any_order_pct']):>7} {_fmt(extra['strict_excl_pct']):>6} "
              f"{'' if r['first_attempt_pct'] is None else format(r['first_attempt_pct'], '.1f'):>6} "
              f"{r['avg_retries'] or 0:>7.2f} {r['avg_latency_s'] or 0:>6.1f} "
              f"{r['avg_tokens'] or 0:>7.0f} {r['avg_cost_usd'] or 0:>8.5f}")

    latest = runs[0]
    print(f"\nFailure categories for latest run {latest['run_id']} ({latest['config']}):")
    for category, count in store.category_counts(latest["run_id"]).items():
        print(f"  {category:<25} {count}")

    if args.failures:
        with closing(sqlite3.connect(get_settings().app_db_path)) as conn:
            rows = conn.execute(
                "SELECT question_id, category, question, gold_sql, pred_sql, error FROM eval_results "
                "WHERE run_id = ? AND correct = 0 ORDER BY question_id", (latest["run_id"],)).fetchall()
        for qid, category, question, gold, pred, error in rows:
            print(f"\nq{qid} [{category}] {question}\n  gold: {gold}\n  pred: {pred}")
            if error:
                print(f"  error: {error}")


if __name__ == "__main__":
    main()
