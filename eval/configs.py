"""The system configurations we compare. Each one turns a question into SQL.

Every config is a function with the same signature:
    predict(question: EvalQuestion) -> Prediction
so the runner doesn't care how the SQL was produced. The other configs add:
    "explorer"   : + Schema Explorer with schema retrieval
    "debugger"   : + Executor/Debugger repair loop
    "full"       : + few-shot and glossary retrieval
"""

from collections.abc import Callable

from pydantic import BaseModel

from app.agents.schema_explorer import explore
from app.agents.writer import write_sql_one_shot
from app.graph.workflow import run_question
from app.schemas import TokenUsage
from app.tools.db import get_schema_ddl
from eval.dataset import EvalQuestion


class Prediction(BaseModel):
    sql: str | None
    usage: TokenUsage = TokenUsage()
    retries: int = 0          # repair attempts (always 0 for the baseline)
    first_sql: str | None = None  # first attempt, to separate "planning" from "repair" gains
    error: str | None = None  # set when no SQL could be produced


def predict_baseline(q: EvalQuestion) -> Prediction:
    """Config 1: full raw DDL in the prompt, one LLM call, no repair."""
    result = write_sql_one_shot(q.question, get_schema_ddl(q.db_id))
    sql = result.candidate.sql if result.candidate else None
    return Prediction(sql=sql, usage=result.usage, error=result.error)


def predict_explorer(q: EvalQuestion) -> Prediction:
    """Config 2: Schema Explorer summary (keys, example values, retrieval on
    large schemas) instead of raw DDL. Still one LLM call, no repair."""
    return _explorer(q, profile=False)


def _explorer(q: EvalQuestion, profile: bool) -> Prediction:
    summary = explore(q.question, q.db_id, profile=profile)
    result = write_sql_one_shot(q.question, summary.to_prompt_text())
    sql = result.candidate.sql if result.candidate else None
    return Prediction(sql=sql, usage=result.usage, error=result.error)


def predict_explorer_profiled(q: EvalQuestion) -> Prediction:
    """Config 2 + data-quirk notes and join paths in the summary.
    The only difference from "explorer" is the schema text, so a paired
    comparison of the two isolates the effect of the profile."""
    return _explorer(q, profile=True)


CONFIGS: dict[str, Callable[[EvalQuestion], Prediction]] = {
    "baseline": predict_baseline,
    "explorer": predict_explorer,
    "explorer_profiled": predict_explorer_profiled,
}


def predict_debugger(q: EvalQuestion, use_knowledge: bool = False) -> Prediction:
    """Config 3: the LangGraph workflow (Explorer -> planning Writer ->
    Executor/Debugger repair loop, max 3 retries). No clarification: the eval
    has no human to answer, so the Writer must make an assumption."""
    state = run_question(q.question, q.db_id, allow_clarification=False, use_knowledge=use_knowledge)
    attempts = state.sql_history
    return Prediction(
        sql=attempts[-1].sql if attempts else None,
        first_sql=attempts[0].sql if attempts else None,
        usage=state.usage,
        retries=state.retry_count,
        error=None if attempts else "; ".join(state.errors) or "no SQL produced",
    )


CONFIGS["debugger"] = predict_debugger


def predict_full(q: EvalQuestion) -> Prediction:
    """Config 4: config 3 + few-shot examples and glossary retrieval.
    On Spider the examples come from Spider TRAIN (disjoint databases, dev
    duplicates removed, see app/rag/examples.py) and no glossary exists, so this
    config measures few-shot retrieval; the glossary only acts on Chinook."""
    return predict_debugger(q, use_knowledge=True)


CONFIGS["full"] = predict_full
