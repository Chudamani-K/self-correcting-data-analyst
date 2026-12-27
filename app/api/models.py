"""Request and response bodies of the API (Pydantic, so FastAPI validates them
and documents them at /docs automatically).

The response is a FLAT view of AgentState made for clients: it leaves out
internal fields (schema_summary, current_sql, allow_clarification, ...) so the
UI doesn't depend on how the graph is built inside.
"""

from typing import Any

from pydantic import BaseModel, Field

from app.graph.workflow import TurnResult
from app.schemas import QueryPlan, SqlAttempt, TokenUsage

# db_ids become folder names (data/dbs/<db_id>/), so allow only safe characters:
# no "/", "\" or "..", which would let a request read files outside data/.
DB_ID_PATTERN = r"^[A-Za-z0-9_]{1,64}$"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    db_id: str = Field(default="chinook", pattern=DB_ID_PATTERN)
    thread_id: str | None = Field(default=None, description="Continue this conversation; omit to start a new one.")


class ResumeRequest(BaseModel):
    thread_id: str
    # Clarification: the user's text. Approval: true / false.
    answer: str | bool


class TurnResponse(BaseModel):
    thread_id: str
    status: str                    # running | success | failed | needs_clarification | rejected
    interrupt: dict | None = None  # {"type": "clarification"|"approval", ...} when the run is paused
    question: str
    db_id: str
    plan: QueryPlan | None = None
    sql_history: list[SqlAttempt] = []
    columns: list[str] = []
    rows: list[list[Any]] = []
    total_rows: int = 0
    truncated: bool = False        # the agent hit its row LIMIT
    chart_spec: dict | None = None
    insight: str | None = None
    errors: list[str] = []
    retry_count: int = 0
    usage: TokenUsage = TokenUsage()

    @classmethod
    def from_turn(cls, turn: TurnResult) -> "TurnResponse":
        state = turn.state
        result = state.result_preview
        return cls(
            thread_id=turn.thread_id, status=state.status, interrupt=turn.interrupt,
            question=state.question, db_id=state.db_id, plan=state.plan, sql_history=state.sql_history,
            columns=result.columns if result else [],
            # All rows (already capped at settings.max_rows by the safety layer), so the UI
            # draws the chart from the same data the insight was written from.
            rows=[list(row) for row in result.rows] if result else [],
            total_rows=len(result.rows) if result else 0, truncated=bool(result and result.truncated),
            chart_spec=state.chart_spec, insight=state.insight, errors=state.errors,
            retry_count=state.retry_count, usage=state.usage,
        )


class ErrorResponse(BaseModel):
    detail: str
    run_id: str | None = None  # quote this when reporting a problem; it's in logs/app.jsonl
