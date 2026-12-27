"""Run one configuration over the eval sample and store the results.

    uv run python -m eval.run_eval --config baseline --n 50          # the original 50-question sample
    uv run python -m eval.run_eval --config baseline --split tune    # fresh 100-question tuning split
    uv run python -m eval.run_eval --config baseline --split test    # fresh 200-question held-out split
    uv run python -m eval.run_eval --resume <run_id>      # continue an interrupted run
    uv run python -m eval.report                           # print the results

For each question:
  1. Ask the configured system for SQL (timed, tokens counted).
  2. Execute gold SQL and predicted SQL on the read-only database.
  3. Compare results (execution accuracy) and assign a category.
  4. Save the row to SQLite immediately, plus its score under the extra
     metrics (eval/scores.py) in eval_rescores.
"""

import argparse
import logging
import sqlite3
import time

from app.config import get_settings
from app.llm import LLMQuotaExhaustedError
from app.logging_setup import new_run_id, set_run_id, setup_logging
from app.tools.db import QueryTimeoutError, run_query
from eval import store
from eval.configs import CONFIGS, Prediction
from eval.dataset import EvalQuestion, load_questions
from eval.metrics import classify_sql_error, results_match
from eval.rescore import EXTRA_METRICS
from eval.scores import EVAL_MAX_ROWS, EVAL_TIMEOUT_S, score_sql

logger = logging.getLogger(__name__)


def cost_usd(pred: Prediction) -> float:
    s = get_settings()
    return (pred.usage.input_tokens * s.price_input_per_m
            + pred.usage.output_tokens * s.price_output_per_m) / 1_000_000


def score(q: EvalQuestion, pred: Prediction) -> tuple[bool, str, str | None]:
    """Return (correct, category, error_message) for one prediction."""
    if pred.sql is None:
        return False, "generation_error", pred.error

    gold = run_query(q.db_id, q.gold_sql, EVAL_MAX_ROWS, EVAL_TIMEOUT_S)  # known to work (see dataset.py)
    try:
        got = run_query(q.db_id, pred.sql, EVAL_MAX_ROWS, EVAL_TIMEOUT_S)
    except (sqlite3.Error, QueryTimeoutError) as error:
        return False, classify_sql_error(str(error)), str(error)

    if results_match(gold.rows, got.rows, q.gold_sql):
        return True, "correct", None
    if not got.rows and gold.rows:
        return False, "empty_result", None
    return False, "wrong_result", None


def evaluate(run_id: str, config: str, questions: list[EvalQuestion]) -> None:
    predict = CONFIGS[config]
    done = store.done_question_ids(run_id)
    todo = [q for q in questions if q.question_id not in done]
    logger.info("Run %s (%s): %d questions to do, %d already done", run_id, config, len(todo), len(done))

    for i, q in enumerate(todo, start=1):
        start = time.perf_counter()
        pred = predict(q)
        latency = time.perf_counter() - start  # includes rate-limiter waiting and retries; excludes scoring
        correct, category, error = score(q, pred)
        first_correct = None
        if pred.first_sql is not None:  # only the graph configs have a separate first attempt
            if pred.first_sql == pred.sql:
                first_correct = correct
            else:
                first_correct = score(q, pred.model_copy(update={"sql": pred.first_sql}))[0]

        store.save_result(run_id, store.QuestionResult(
            question_id=q.question_id, db_id=q.db_id, question=q.question, gold_sql=q.gold_sql,
            pred_sql=pred.sql, correct=correct, category=category, error=error, retries=pred.retries,
            latency_s=round(latency, 3), input_tokens=pred.usage.input_tokens,
            output_tokens=pred.usage.output_tokens, cost_usd=cost_usd(pred), first_correct=first_correct,
        ))
        for metric in EXTRA_METRICS:
            store.save_rescore(run_id, q.question_id, metric, score_sql(q.db_id, q.gold_sql, pred.sql, metric))
        logger.info("[%d/%d] q%d %s: %s", i, len(todo), q.question_id, q.db_id, category)

    store.finish_run(run_id)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the text-to-SQL eval")
    parser.add_argument("--config", choices=sorted(CONFIGS), default="baseline")
    parser.add_argument("--n", type=int, default=50, help="number of questions in the original sample")
    parser.add_argument("--split", choices=["sample", "tune", "test"], default="sample",
                        help="sample = the original (now seen) 50 questions; tune/test = fresh splits")
    parser.add_argument("--resume", metavar="RUN_ID", help="continue an interrupted run")
    args = parser.parse_args()

    setup_logging()
    settings = get_settings()
    settings.require_api_key()

    if args.resume:
        run = store.get_run(args.resume)
        if run is None:
            raise SystemExit(f"No run with id {args.resume}")
        run_id, config, question_set = run["run_id"], run["config"], store.question_set(run)
        set_run_id(run_id)  # log lines of the resumed part carry the same run ID
        questions = load_questions(question_set)
    else:
        run_id, config = new_run_id(), args.config
        question_set = f"sample_{args.n}" if args.split == "sample" else args.split
        questions = load_questions(question_set)
        store.start_run(run_id, config, settings.llm_label, len(questions), question_set)

    try:
        evaluate(run_id, config, questions)
    except KeyboardInterrupt:
        print(f"\nInterrupted. Resume with: uv run python -m eval.run_eval --resume {run_id}")
        return
    except LLMQuotaExhaustedError as error:
        # The question that hit the quota was NOT saved, so resuming redoes it.
        print(f"\nStopped: {error}\nResume later with: uv run python -m eval.run_eval --resume {run_id}")
        return
    print(f"\nDone. Run id: {run_id}. See results with: uv run python -m eval.report")


if __name__ == "__main__":
    main()
