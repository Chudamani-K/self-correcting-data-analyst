"""AgentState: everything the graph knows about one question, in one typed object.

Each node reads what it needs and returns a dict of the fields it changed;
LangGraph merges that into the state (nodes never mutate it in place). It is a
Pydantic model, so fields have types and defaults.

"""

from typing import Literal

from pydantic import BaseModel

from app.schemas import QueryPlan, SchemaSummary, SqlAttempt, TokenUsage
from app.tools.db import QueryResult


class ConversationTurn(BaseModel):
    """One finished question of a conversation, kept for follow-ups (memory)."""

    question: str
    sql: str | None = None      # the final SQL, if any
    status: str
    row_count: int | None = None
    # The first rows of the answer, as text. A follow-up like "break down THEIR
    # invoices" needs to know who "they" were: the SQL alone says "top 3 by
    # total", but the Writer can only keep the same people if it sees them.
    result_sample: str | None = None


class AgentState(BaseModel):
    # ----- input -----
    question: str
    db_id: str
    run_id: str = "-"
    allow_clarification: bool = True   # False in the eval (no human to answer)
    auto_approve: bool = False         # True in the eval: skip the approval interrupt
    max_retries: int = 3               # repair rounds after the first attempt
    with_report: bool = True           # False in the eval: SQL accuracy doesn't need charts
    use_knowledge: bool = True         # few-shot + glossary retrieval (eval config 4 vs config 3)
    profile_schema: bool | None = None  # data-quirk notes + join paths; None = the schema_profile setting

    # ----- Schema Explorer -----
    schema_summary: SchemaSummary | None = None

    # ----- retrieved knowledge (config 4), prepared by the Explorer for the Writer -----
    glossary_text: str = ""            # business definitions that match the question
    examples_text: str = ""            # similar solved question -> SQL examples

    # ----- Query Writer -----
    plan: QueryPlan | None = None
    current_sql: str | None = None     # the attempt waiting to be executed

    # ----- Executor/Debugger -----
    sql_history: list[SqlAttempt] = []  # every attempt with its outcome and diagnosis
    result_preview: QueryResult | None = None  # rows of the successful query
    retry_count: int = 0

    # ----- human in the loop -----
    clarification_needed: str | None = None  # the question to ask the user
    approval_status: Literal["not_required", "pending", "approved", "rejected"] = "not_required"
    approval_reasons: list[str] = []         # why the current query needs approval

    # ----- conversation memory -----
    # Survives between questions on the same thread_id (stored by the checkpointer).
    conversation: list[ConversationTurn] = []

    # ----- Insight Reporter -----
    # A plain dict (ChartSpec.model_dump()), not the Plotly figure: small, JSON-safe
    # in the checkpoint, and the UI rebuilds the figure from spec + result_preview.
    chart_spec: dict | None = None
    insight: str | None = None
    insight_grounded: bool | None = None  # False = the LLM insight failed the number check

    # ----- bookkeeping -----
    status: Literal["running", "success", "failed", "needs_clarification", "rejected"] = "running"
    errors: list[str] = []             # user-facing messages (clear, non-technical)
    usage: TokenUsage = TokenUsage()   # tokens over all LLM calls of this run
