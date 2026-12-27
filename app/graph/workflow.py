"""The LangGraph workflow: nodes (what each step does) + edges (what comes next).

Each node is a small function: take the state, call ONE agent or tool, return
the fields that changed. The agents don't know about the graph, and the graph
doesn't know about prompts. That separation is what makes both testable.

See app/graph/routing.py for the control-flow diagram.

`interrupt()` plus a checkpointer lets a run pause to ask the user, be saved to
SQLite and resume later, even from another process. The same checkpointer,
keyed by thread_id, holds the conversation memory.

On resume, LangGraph re-runs the interrupted node from its start and
`interrupt()` returns the answer, so code before `interrupt()` runs twice and
must be side-effect free.
"""

import logging
import sqlite3
import uuid
from functools import lru_cache

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from app.agents.executor_debugger import diagnose, execute
from app.agents.insight_reporter import report, template_insight
from app.agents.schema_explorer import explore
from app.agents.writer import write_sql
from app.rag.examples import examples_to_prompt, retrieve_examples
from app.rag.glossary import glossary_to_prompt, retrieve_glossary
from app.config import get_settings
from app.graph import routing
from app.graph.state import AgentState, ConversationTurn
from app.schemas import SchemaSummary, TokenUsage
from app.tools.charts import choose_chart
from app.tools.query_cost import expensive_reasons
from app.tools.sql_safety import validate_and_limit

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- nodes

def explore_node(state: AgentState) -> dict:
    summary = explore(state.question, state.db_id, profile=state.profile_schema)
    previous = state.schema_summary
    # Follow-up on the same database: keep tables the previous turn used, so
    # "now break that down by month" still sees them even if retrieval for the
    # short follow-up text wouldn't find them.
    if previous and previous.db_id == state.db_id and state.conversation:
        known = {t.name for t in summary.tables}
        extra = [t for t in previous.tables if t.name not in known]
        summary = SchemaSummary(db_id=summary.db_id, tables=summary.tables + extra,
                                total_tables=summary.total_tables,
                                retrieved=summary.retrieved and len(summary.tables) + len(extra) < summary.total_tables)
    if not state.use_knowledge:
        return {"schema_summary": summary, "glossary_text": "", "examples_text": ""}
    # Knowledge retrieval (config 4): local embeddings, no LLM call. Done once per
    # question here, so repair rounds reuse it instead of searching again.
    return {
        "schema_summary": summary,
        "glossary_text": glossary_to_prompt(retrieve_glossary(state.question, state.db_id)),
        "examples_text": examples_to_prompt(retrieve_examples(state.question, state.db_id), state.db_id),
    }


MEMORY_SAMPLE_ROWS = 10  # rows of each earlier answer the Writer sees (keeps the prompt small)


def _conversation_text(state: AgentState) -> str:
    turns = state.conversation[-get_settings().memory_turns:] if get_settings().memory_turns else []
    blocks = []
    for t in turns:
        block = f"Q: {t.question}\nSQL: {t.sql or '(no successful query)'}"
        if t.result_sample:
            block += f"\nResult ({t.row_count} rows; first rows shown):\n{t.result_sample}"
        blocks.append(block)
    return "\n\n".join(blocks)


def _sample_text(result) -> str | None:
    if result is None or not result.rows:
        return None
    lines = [" | ".join(result.columns)]
    lines += [" | ".join(str(v) for v in row) for row in result.rows[:MEMORY_SAMPLE_ROWS]]
    return "\n".join(lines)


def write_node(state: AgentState) -> dict:
    # Every attempt in the history failed (otherwise we wouldn't be writing again).
    result = write_sql(state.question, state.schema_summary.to_prompt_text(), state.sql_history,
                       allow_clarification=state.allow_clarification,
                       conversation_text=_conversation_text(state),
                       knowledge_text="\n\n".join(t for t in (state.glossary_text, state.examples_text) if t))
    usage = state.usage.add(result.usage)

    if result.output is None:
        return {"current_sql": None, "usage": usage,
                "errors": [*state.errors, "I couldn't generate a query for this question."]}

    plan = result.output.plan
    if plan.ambiguous and state.allow_clarification and not state.sql_history:
        return {"plan": plan, "usage": usage, "status": "needs_clarification",
                "clarification_needed": plan.clarifying_question or "Could you rephrase the question?"}

    return {"plan": plan, "current_sql": result.output.sql or None, "usage": usage}


def clarify_node(state: AgentState) -> dict:
    """Pause and ask the user. On resume, `interrupt` returns their answer."""
    answer = interrupt({"type": "clarification", "question": state.clarification_needed})
    logger.info("Clarification received")
    return {
        "question": f"{state.question}\n(Clarification from the user: {answer})",
        "clarification_needed": None,
        "status": "running",
        "allow_clarification": False,  # ask at most once per question
    }


def approval_node(state: AgentState) -> dict:
    """Pause for approval if the query looks expensive (EXPLAIN + heuristics)."""
    settings = get_settings()
    checked = validate_and_limit(state.current_sql, settings.max_rows)
    if not checked.ok:
        return {"approval_status": "not_required", "approval_reasons": []}  # execute() reports it

    reasons = expensive_reasons(checked.sql, state.db_id, settings.large_table_rows)
    if not reasons:
        return {"approval_status": "not_required", "approval_reasons": []}
    if state.auto_approve:
        return {"approval_status": "approved", "approval_reasons": reasons}

    decision = interrupt({"type": "approval", "sql": state.current_sql, "reasons": reasons})
    approved = decision is True or str(decision).strip().lower() in {"y", "yes", "approve", "approved", "true"}
    logger.info("Approval decision", extra={"approved": approved})
    return {"approval_status": "approved" if approved else "rejected", "approval_reasons": reasons}


def execute_node(state: AgentState) -> dict:
    outcome = execute(state.current_sql, state.db_id, state.schema_summary)
    return {"sql_history": [*state.sql_history, outcome.attempt],
            "result_preview": outcome.result,
            "current_sql": None}


def diagnose_node(state: AgentState) -> dict:
    failed = state.sql_history[-1]
    result = diagnose(state.question, failed, state.schema_summary)
    # Attach the diagnosis to the attempt it explains (copy, don't mutate the state).
    updated = failed.model_copy(update={"diagnosis": result.diagnosis})
    logger.info("Diagnosis", extra={"category": failed.category,
                                    "fix": result.diagnosis.fix_instruction})
    return {"sql_history": [*state.sql_history[:-1], updated],
            "retry_count": state.retry_count + 1,
            "usage": state.usage.add(result.usage)}


def _remember(state: AgentState, status: str) -> list[ConversationTurn]:
    """Append this question to the conversation memory."""
    last = state.sql_history[-1] if state.sql_history else None
    ok = status == "success" and last is not None
    # rstrip(";"): the Writer may reuse this SQL inside a CTE, where a ";" breaks it.
    turn = ConversationTurn(question=state.question, status=status,
                            sql=last.sql.strip().rstrip(";") if ok else None,
                            row_count=last.row_count if ok else None,
                            result_sample=_sample_text(state.result_preview) if ok else None)
    return [*state.conversation, turn]


def report_node(state: AgentState) -> dict:
    """Agent 4: chart + insight for the accepted result.

    A reporting failure must never lose a correct answer: if the LLM call
    fails, we still return the chart and a template sentence.
    """
    if not state.with_report or state.result_preview is None:
        return {}
    try:
        result = report(state.question, state.result_preview)
    except Exception:  # noqa: BLE001 - the rows are already correct; degrade, don't fail
        logger.exception("Insight Reporter failed; using the template insight")
        spec = choose_chart(state.result_preview, title=state.question[:80])
        return {"chart_spec": spec.model_dump(), "insight_grounded": False,
                "insight": template_insight(state.result_preview, spec)}
    return {"chart_spec": result.chart_spec.model_dump(), "insight": result.insight,
            "insight_grounded": result.grounded, "usage": state.usage.add(result.usage)}


def finish_node(state: AgentState) -> dict:
    latest = state.sql_history[-1]
    errors = list(state.errors)
    if latest.category == "empty_result":
        errors.append("The query ran correctly but found no matching data.")
    return {"status": "success", "errors": errors, "conversation": _remember(state, "success")}


def give_up_node(state: AgentState) -> dict:
    attempts = len(state.sql_history)
    message = (f"Sorry, I couldn't answer this reliably after {attempts} attempt(s). "
               "The attempts and what went wrong are listed below.") if attempts else \
        "Sorry, I couldn't generate a query for this question."
    logger.warning("Giving up", extra={"attempts": attempts})
    return {"status": "failed", "errors": [*state.errors, message], "result_preview": None,
            "conversation": _remember(state, "failed")}


def rejected_node(state: AgentState) -> dict:
    return {"status": "rejected", "result_preview": None,
            "errors": [*state.errors, "OK, I didn't run that query. You can rephrase the question "
                                      "with a filter (e.g. a date range) to make it cheaper."],
            "conversation": _remember(state, "rejected")}


# --------------------------------------------------------------------------- graph

def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)
    for name, node in [("explore", explore_node), ("write", write_node), ("clarify", clarify_node),
                       ("approve", approval_node), ("execute", execute_node), ("diagnose", diagnose_node),
                       ("report", report_node), ("finish", finish_node), ("give_up", give_up_node),
                       ("rejected", rejected_node)]:
        graph.add_node(name, node)

    graph.add_edge(START, "explore")
    graph.add_edge("explore", "write")
    graph.add_conditional_edges("write", routing.route_after_write, ["clarify", "give_up", "approve"])
    graph.add_edge("clarify", "write")  # after the user answers, write again
    graph.add_conditional_edges("approve", routing.route_after_approval, ["execute", "rejected"])
    # Routing says "finish"; on the way there the Insight Reporter runs first.
    graph.add_conditional_edges("execute", routing.route_after_execute,
                                {"finish": "report", "diagnose": "diagnose", "give_up": "give_up"})
    graph.add_edge("report", "finish")
    graph.add_edge("diagnose", "write")  # the repair loop
    for terminal in ("finish", "give_up", "rejected"):
        graph.add_edge(terminal, END)
    return graph


# Our own classes that may be stored in a checkpoint. The checkpointer only
# re-creates classes on this allow-list when loading, so a tampered checkpoint
# file can't make it instantiate arbitrary Python classes.
_CHECKPOINT_TYPES = [
    ("app.schemas", name) for name in ("SchemaSummary", "TableInfo", "ColumnInfo", "ForeignKey", "QueryPlan",
                                       "SqlAttempt", "Diagnosis", "TokenUsage")
] + [("app.tools.db", "QueryResult"), ("app.graph.state", "ConversationTurn"),
     ("app.graph.state", "AgentState")]


@lru_cache(maxsize=2)
def get_app(persistent: bool = True):
    """Compiled graph with a checkpointer.

    persistent=True : SqliteSaver in data/checkpoints.sqlite. Paused runs and
                      conversations survive restarts and can be resumed by the API.
    persistent=False: InMemorySaver, used by the eval (no human, nothing to keep).
    """
    if persistent:
        path = get_settings().data_dir / "checkpoints.sqlite"
        path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: FastAPI may call us from different worker threads.
        checkpointer = SqliteSaver(sqlite3.connect(path, check_same_thread=False),
                                   serde=JsonPlusSerializer(allowed_msgpack_modules=_CHECKPOINT_TYPES))
    else:
        checkpointer = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=_CHECKPOINT_TYPES))
    return build_graph().compile(checkpointer=checkpointer)


# --------------------------------------------------------------------------- public API

class TurnResult(BaseModel):
    """What the caller gets back: the state, and the pending question if paused."""

    thread_id: str
    state: AgentState
    interrupt: dict | None = None  # {"type": "clarification"|"approval", ...} when paused


def _config(thread_id: str, retries: int) -> dict:
    # Each repair round is ~4 steps (diagnose, write, approve, execute). The
    # recursion limit is a safety net against an infinite loop from a routing bug.
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 14 + 4 * retries}


def _result(app, thread_id: str, output: dict) -> TurnResult:
    pending = output.get("__interrupt__") or []
    state = AgentState.model_validate(app.get_state({"configurable": {"thread_id": thread_id}}).values)
    return TurnResult(thread_id=thread_id, state=state, interrupt=pending[0].value if pending else None)


def ask(question: str, db_id: str, thread_id: str | None = None, *, allow_clarification: bool = True,
        auto_approve: bool = False, persistent: bool = True, max_retries: int | None = None,
        with_report: bool = True, use_knowledge: bool = True,
        profile_schema: bool | None = None) -> TurnResult:
    """Start a new question, on a new or existing conversation (thread_id)."""
    app = get_app(persistent)
    thread_id = thread_id or uuid.uuid4().hex
    retries = get_settings().max_retries if max_retries is None else max_retries
    config = _config(thread_id, retries)

    previous = app.get_state(config).values
    same_db = bool(previous) and previous.get("db_id") == db_id
    # Reset every per-question field explicitly. Fields we don't pass keep their
    # checkpointed value, which is exactly how memory (conversation,
    # schema_summary) carries over to the next question on the same thread.
    fresh = {
        "question": question, "db_id": db_id, "allow_clarification": allow_clarification,
        "auto_approve": auto_approve, "max_retries": retries, "with_report": with_report, "use_knowledge": use_knowledge,
        "profile_schema": profile_schema,
        "glossary_text": "", "examples_text": "",
        "plan": None, "current_sql": None, "sql_history": [], "result_preview": None, "retry_count": 0,
        "clarification_needed": None, "approval_status": "not_required", "approval_reasons": [],
        "chart_spec": None, "insight": None, "insight_grounded": None, "status": "running", "errors": [], "usage": TokenUsage(),
    }
    if not same_db:  # new conversation, or the user switched database: forget the old context
        fresh.update({"conversation": [], "schema_summary": None})

    output = app.invoke(fresh, config=config)
    return _result(app, thread_id, output)


def resume(thread_id: str, answer, persistent: bool = True) -> TurnResult:
    """Continue a paused run with the user's clarification text or approval (True/False)."""
    app = get_app(persistent)
    retries = AgentState.model_validate(
        app.get_state({"configurable": {"thread_id": thread_id}}).values).max_retries
    output = app.invoke(Command(resume=answer), config=_config(thread_id, retries))
    return _result(app, thread_id, output)


def get_thread(thread_id: str, persistent: bool = True) -> TurnResult | None:
    """Current state of a conversation, or None if the thread_id is unknown.

    If the run is paused, `interrupt` holds the pending question, so a client
    that lost its connection (or a refreshed browser) can pick up where it was.
    """
    app = get_app(persistent)
    snapshot = app.get_state({"configurable": {"thread_id": thread_id}})
    if not snapshot.values:
        return None
    pending = [i for task in snapshot.tasks for i in task.interrupts]
    return TurnResult(thread_id=thread_id, state=AgentState.model_validate(snapshot.values),
                      interrupt=pending[0].value if pending else None)


def run_question(question: str, db_id: str, allow_clarification: bool = False,
                 max_retries: int | None = None, use_knowledge: bool = False,
                 profile_schema: bool = False) -> AgentState:
    """One-off question with no human in the loop (used by the eval).

    No chart/insight: execution accuracy only needs the SQL, and skipping the
    Reporter saves one LLM call per question.
    """
    result = ask(question, db_id, allow_clarification=allow_clarification, auto_approve=True,
                 persistent=False, max_retries=max_retries, with_report=False, use_knowledge=use_knowledge,
                 profile_schema=profile_schema)
    return result.state


def failure_report(state: AgentState) -> str:
    """Plain-text list of every attempt, for the CLI (the UI shows the same data)."""
    lines = []
    for number, attempt in enumerate(state.sql_history, start=1):
        lines.append(f"Attempt {number}: {attempt.category}"
                     + (f" ({attempt.row_count} rows)" if attempt.row_count is not None else ""))
        lines.append("  " + attempt.sql.replace("\n", "\n  "))
        if attempt.error:
            lines.append(f"  Problem: {attempt.error}")
        if attempt.diagnosis:
            lines.append(f"  Fix: {attempt.diagnosis.fix_instruction}")
    return "\n".join(lines)
