"""Save eval runs and per-question results in SQLite (data/app.db).

Results are kept in SQLite so runs can be compared with SQL; the Streamlit
Evaluation page reads the same tables.

Each question's result is committed as soon as it's done, so a run that is
interrupted (Ctrl+C, rate limit, crash) can be resumed without redoing work.
"""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from pydantic import BaseModel

from app.config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id       TEXT PRIMARY KEY,
    config       TEXT NOT NULL,     -- e.g. 'baseline'
    model        TEXT NOT NULL,
    n_questions  INTEGER NOT NULL,
    started_at   TEXT NOT NULL,
    finished_at  TEXT
);
CREATE TABLE IF NOT EXISTS eval_results (
    run_id         TEXT NOT NULL REFERENCES eval_runs(run_id),
    question_id    INTEGER NOT NULL,
    db_id          TEXT NOT NULL,
    question       TEXT NOT NULL,
    gold_sql       TEXT NOT NULL,
    pred_sql       TEXT,
    correct        INTEGER NOT NULL,  -- 1 / 0
    category       TEXT NOT NULL,     -- 'correct', 'wrong_result', 'syntax_error', ...
    error          TEXT,
    retries        INTEGER NOT NULL DEFAULT 0,
    latency_s      REAL NOT NULL,
    input_tokens   INTEGER NOT NULL,
    output_tokens  INTEGER NOT NULL,
    cost_usd       REAL NOT NULL,
    first_correct  INTEGER,           -- was the FIRST attempt correct? (NULL for one-shot configs)
    PRIMARY KEY (run_id, question_id)
);
-- Re-scoring with other metrics (eval/rescore.py). eval_results is never changed:
-- its `correct` column stays the original strict score.
CREATE TABLE IF NOT EXISTS eval_rescores (
    run_id       TEXT NOT NULL REFERENCES eval_runs(run_id),
    question_id  INTEGER NOT NULL,
    metric       TEXT NOT NULL,       -- a name from eval.metrics.METRICS, e.g. 'any_column_order'
    correct      INTEGER NOT NULL,    -- 1 / 0
    PRIMARY KEY (run_id, question_id, metric)
);
-- LLM-judge scores for insight quality (never used for SQL correctness).
CREATE TABLE IF NOT EXISTS insight_judgements (
    judge_run_id   TEXT NOT NULL,
    model          TEXT NOT NULL,
    question       TEXT NOT NULL,
    sql            TEXT,
    insight        TEXT,
    grounded_check INTEGER,          -- our number check passed? (1/0)
    faithful       INTEGER,          -- judge: 1-5, every claim supported by the rows
    relevant       INTEGER,          -- judge: 1-5, answers the question asked
    clear          INTEGER,          -- judge: 1-5, plain English for a business user
    issues         TEXT,             -- judge: unsupported or wrong claims, if any
    created_at     TEXT NOT NULL,
    PRIMARY KEY (judge_run_id, question)
);
"""


class QuestionResult(BaseModel):
    question_id: int
    db_id: str
    question: str
    gold_sql: str
    pred_sql: str | None
    correct: bool
    category: str
    error: str | None = None
    retries: int = 0
    latency_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    first_correct: bool | None = None


def _connect() -> sqlite3.Connection:
    """Read-write connection to OUR app database (not the analytics DBs)."""
    path = get_settings().app_db_path
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row  # rows behave like dicts: row["config"]
    conn.executescript(SCHEMA)
    _add_missing_columns(conn)
    return conn


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    """Tiny migrations (`CREATE TABLE IF NOT EXISTS` never changes an existing table):
      * runs created before the repair loop lack eval_results.first_correct
      * runs created before the fresh splits lack eval_runs.question_set; NULL
        means the original sample ("sample_<n_questions>"), see question_set()."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(eval_results)")}
    if "first_correct" not in columns:
        conn.execute("ALTER TABLE eval_results ADD COLUMN first_correct INTEGER")
    run_columns = {row[1] for row in conn.execute("PRAGMA table_info(eval_runs)")}
    if "question_set" not in run_columns:
        conn.execute("ALTER TABLE eval_runs ADD COLUMN question_set TEXT")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def start_run(run_id: str, config: str, model: str, n_questions: int, question_set: str) -> None:
    with closing(_connect()) as conn, conn:  # second `conn` = commit on success
        conn.execute("INSERT INTO eval_runs (run_id, config, model, n_questions, started_at, question_set) "
                     "VALUES (?, ?, ?, ?, ?, ?)", (run_id, config, model, n_questions, _now(), question_set))


def question_set(run: dict) -> str:
    """The run's question set; runs from before the splits used the original sample."""
    return run.get("question_set") or f"sample_{run.get('n_questions', run.get('planned'))}"


def finish_run(run_id: str) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute("UPDATE eval_runs SET finished_at = ? WHERE run_id = ?", (_now(), run_id))


def get_run(run_id: str) -> dict | None:
    with closing(_connect()) as conn:
        row = conn.execute("SELECT * FROM eval_runs WHERE run_id = ?", (run_id,)).fetchone()
    return dict(row) if row else None


def done_question_ids(run_id: str) -> set[int]:
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT question_id FROM eval_results WHERE run_id = ?", (run_id,)).fetchall()
    return {row[0] for row in rows}


def save_result(run_id: str, r: QuestionResult) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute(
            "INSERT OR REPLACE INTO eval_results VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (run_id, r.question_id, r.db_id, r.question, r.gold_sql, r.pred_sql, int(r.correct),
             r.category, r.error, r.retries, r.latency_s, r.input_tokens, r.output_tokens, r.cost_usd,
             None if r.first_correct is None else int(r.first_correct)),
        )


def save_rescore(run_id: str, question_id: int, metric: str, correct: bool) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute("INSERT OR REPLACE INTO eval_rescores VALUES (?, ?, ?, ?)",
                     (run_id, question_id, metric, int(correct)))


def per_question(run_id: str, metric: str = "strict") -> dict[int, bool]:
    """{question_id: correct} for one run under one metric ('strict' = the stored score)."""
    with closing(_connect()) as conn:
        if metric == "strict":
            rows = conn.execute("SELECT question_id, correct FROM eval_results WHERE run_id = ?", (run_id,))
        else:
            rows = conn.execute("SELECT question_id, correct FROM eval_rescores WHERE run_id = ? AND metric = ?",
                                (run_id, metric))
        return {qid: bool(correct) for qid, correct in rows.fetchall()}


def stored_predictions(run_id: str) -> list[dict]:
    """What a re-score needs: the stored SQL, never the LLM."""
    with closing(_connect()) as conn:
        return [dict(row) for row in conn.execute(
            "SELECT question_id, db_id, gold_sql, pred_sql FROM eval_results WHERE run_id = ?", (run_id,))]


def run_summaries() -> list[dict]:
    """One row per run with the headline metrics, newest first."""
    query = """
        SELECT r.run_id, r.config, r.model, r.started_at, r.finished_at,
               COALESCE(r.question_set, 'sample_' || r.n_questions) AS question_set,
               (SELECT AVG(x.correct) * 100 FROM eval_rescores x
                 WHERE x.run_id = r.run_id AND x.metric = 'any_column_order') AS any_order_accuracy_pct,
               COUNT(e.question_id)          AS answered,
               r.n_questions                 AS planned,
               AVG(e.correct) * 100          AS accuracy_pct,
               AVG(e.first_correct) * 100    AS first_attempt_pct,
               AVG(e.retries)                AS avg_retries,
               AVG(e.latency_s)              AS avg_latency_s,
               AVG(e.input_tokens + e.output_tokens) AS avg_tokens,
               AVG(e.cost_usd)               AS avg_cost_usd
        FROM eval_runs r LEFT JOIN eval_results e USING (run_id)
        GROUP BY r.run_id ORDER BY r.started_at DESC
    """
    with closing(_connect()) as conn:
        return [dict(row) for row in conn.execute(query).fetchall()]


def category_counts(run_id: str) -> dict[str, int]:
    with closing(_connect()) as conn:
        rows = conn.execute(
            "SELECT category, COUNT(*) FROM eval_results WHERE run_id = ? GROUP BY category "
            "ORDER BY COUNT(*) DESC", (run_id,)).fetchall()
    return {row[0]: row[1] for row in rows}


def save_judgement(judge_run_id: str, model: str, row: dict) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute(
            "INSERT OR REPLACE INTO insight_judgements VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (judge_run_id, model, row["question"], row.get("sql"), row.get("insight"),
             None if row.get("grounded_check") is None else int(row["grounded_check"]),
             row.get("faithful"), row.get("relevant"), row.get("clear"), row.get("issues"), _now()),
        )


def judgement_summaries() -> list[dict]:
    """Average judge scores per judge run, newest first."""
    query = """
        SELECT judge_run_id, model, COUNT(*) AS n, MIN(created_at) AS started_at,
               ROUND(AVG(faithful), 2) AS faithful, ROUND(AVG(relevant), 2) AS relevant,
               ROUND(AVG(clear), 2) AS clear, ROUND(100.0 * AVG(grounded_check), 1) AS grounded_pct
        FROM insight_judgements GROUP BY judge_run_id ORDER BY started_at DESC
    """
    with closing(_connect()) as conn:
        return [dict(row) for row in conn.execute(query)]
