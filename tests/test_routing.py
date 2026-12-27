"""Router logic: pure functions of the state, so no LLM or database is needed."""

from app.graph.routing import is_accepted, route_after_approval, route_after_execute, route_after_write
from app.graph.state import AgentState
from app.schemas import SqlAttempt


def _state(*categories: str, retry_count: int = 0, **kwargs) -> AgentState:
    history = [SqlAttempt(sql="SELECT 1", category=c) for c in categories]
    return AgentState(question="q", db_id="d", sql_history=history, retry_count=retry_count, **kwargs)


def test_success_goes_to_finish():
    assert route_after_execute(_state("ok")) == "finish"


def test_failure_with_retries_left_goes_to_debugger():
    assert route_after_execute(_state("syntax_error", retry_count=0)) == "diagnose"


def test_retry_cap_gives_up():
    state = _state("syntax_error", "syntax_error", "syntax_error", "syntax_error", retry_count=3)
    assert route_after_execute(state) == "give_up"


def test_single_empty_result_is_retried():
    assert route_after_execute(_state("empty_result")) == "diagnose"


def test_repeated_empty_result_is_accepted():
    assert is_accepted(_state("empty_result", "empty_result", retry_count=1))


def test_empty_after_a_different_error_is_not_accepted():
    assert not is_accepted(_state("syntax_error", "empty_result", retry_count=1))


def test_hard_errors_are_never_accepted_even_if_repeated():
    assert not is_accepted(_state("unknown_column_or_table", "unknown_column_or_table", retry_count=1))


def test_ambiguity_goes_to_clarify():
    assert route_after_write(_state(status="needs_clarification")) == "clarify"


def test_writer_failure_gives_up():
    assert route_after_write(_state(current_sql=None)) == "give_up"


def test_sql_goes_to_approval_check():
    assert route_after_write(_state(current_sql="SELECT 1")) == "approve"


def test_rejected_query_is_not_executed():
    assert route_after_approval(_state(approval_status="rejected")) == "rejected"
    assert route_after_approval(_state(approval_status="approved")) == "execute"
    assert route_after_approval(_state(approval_status="not_required")) == "execute"
