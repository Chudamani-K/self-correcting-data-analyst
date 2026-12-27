"""Routing: after a node runs, which node comes next?

These are plain functions of the state, with no LLM and no I/O, so they are
trivial to unit-test, and the whole control flow of the agent can be read here.

    explore -> write ─┬─> (ambiguous) ──> clarify [INTERRUPT: ask user] -> write
                      ├─> (writer failed) ─────────────────────────────> give_up -> END
                      └─> approve [INTERRUPT if expensive] ─┬─> (rejected) -> rejected -> END
                                                            └─> execute ─┬─> (ok) ──> report -> finish -> END
                                         (failed, retries left) -> diagnose -> write (loop)
                                         (failed, no retries) ──────────────> give_up -> END

"finish" is the routing label; build_graph() sends it through the Insight
Reporter node ("report": chart + insight) before the finish node.
"""

from app.agents.executor_debugger import SOFT_FAILURES
from app.graph.state import AgentState


def route_after_write(state: AgentState) -> str:
    if state.status == "needs_clarification":
        return "clarify"
    if state.current_sql is None:  # the Writer couldn't produce SQL at all
        return "give_up"
    return "approve"


def route_after_approval(state: AgentState) -> str:
    return "rejected" if state.approval_status == "rejected" else "execute"


def is_accepted(state: AgentState) -> bool:
    """Did the latest attempt succeed?

    'ok' always counts. A soft failure (empty or implausible result) is also
    accepted when the previous attempt had the SAME soft failure: two queries
    in a row agreeing that the answer is empty is good evidence that it really is
    (some questions legitimately have no rows). Without this rule the loop would
    keep "fixing" a correct empty answer into a wrong non-empty one.
    """
    history = state.sql_history
    if not history:
        return False
    latest = history[-1].category
    if latest == "ok":
        return True
    return latest in SOFT_FAILURES and len(history) >= 2 and history[-2].category == latest


def route_after_execute(state: AgentState) -> str:
    if is_accepted(state):
        return "finish"
    if state.retry_count >= state.max_retries:
        return "give_up"
    return "diagnose"
