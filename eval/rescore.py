"""Re-score stored runs with the extra metrics, from the SQL saved with each result.

    uv run python -m eval.rescore              # every run, only questions not yet re-scored
    uv run python -m eval.rescore --force      # recompute everything

Writes to the eval_rescores table only. eval_results (the original scores) is
never touched. No LLM calls: it re-runs the stored gold and predicted SQL on
the read-only databases. New runs are re-scored automatically by run_eval.
"""

import argparse

from eval import store
from eval.scores import score_sql

EXTRA_METRICS = ["any_column_order"]


def rescore_run(run_id: str, force: bool = False) -> int:
    """Re-score one run; returns how many results were (re)computed."""
    done = 0
    for metric in EXTRA_METRICS:
        already = set() if force else set(store.per_question(run_id, metric))
        for row in store.stored_predictions(run_id):
            if row["question_id"] in already:
                continue
            ok = score_sql(row["db_id"], row["gold_sql"], row["pred_sql"], metric)
            store.save_rescore(run_id, row["question_id"], metric, ok)
            done += 1
    return done


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-score stored eval runs with extra metrics")
    parser.add_argument("--force", action="store_true", help="recompute results already re-scored")
    args = parser.parse_args()
    for run in store.run_summaries():
        count = rescore_run(run["run_id"], force=args.force)
        print(f"{run['run_id']} ({run['config']}): {count} results re-scored")


if __name__ == "__main__":
    main()
