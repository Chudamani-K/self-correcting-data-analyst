"""Human-in-the-loop and memory, tested on the REAL graph with a fake Writer.

The Writer is replaced by a function that returns fixed SQL, and the Insight
Reporter by one that returns a fixed insight, so these tests run offline and check LangGraph's
interrupt / resume / checkpoint behaviour, not the LLM.
"""

import pytest

from app.config import get_settings
from app.graph import workflow
from tests.fakes import fake_reporter, fake_writer  # noqa: F401 (fake_reporter is a fixture)


@pytest.fixture(autouse=True)
def offline_reporter(fake_reporter):
    """Every test here uses the fake Reporter."""


@pytest.fixture
def low_threshold(monkeypatch):
    """Make Chinook's Track table (3,503 rows) count as 'large'."""
    monkeypatch.setattr(get_settings(), "large_table_rows", 2000)


def test_expensive_query_pauses_for_approval_and_runs_when_approved(monkeypatch, low_threshold):
    monkeypatch.setattr(workflow, "write_sql", fake_writer("SELECT Name FROM Track WHERE Milliseconds > 0"))
    result = workflow.ask("long tracks", "chinook", persistent=False)

    assert result.interrupt["type"] == "approval"
    assert result.state.sql_history == []           # nothing ran yet
    result = workflow.resume(result.thread_id, True, persistent=False)
    assert result.interrupt is None
    assert result.state.status == "success"
    assert result.state.approval_status == "approved"


def test_rejected_query_never_runs(monkeypatch, low_threshold):
    monkeypatch.setattr(workflow, "write_sql", fake_writer("SELECT Name FROM Track WHERE Milliseconds > 0"))
    result = workflow.ask("long tracks", "chinook", persistent=False)
    result = workflow.resume(result.thread_id, False, persistent=False)
    assert result.state.status == "rejected"
    assert result.state.sql_history == []


def test_cheap_query_needs_no_approval(monkeypatch):
    monkeypatch.setattr(workflow, "write_sql", fake_writer("SELECT Name FROM Artist WHERE ArtistId = 1"))
    result = workflow.ask("artist 1", "chinook", persistent=False)
    assert result.interrupt is None and result.state.status == "success"


def test_clarification_pauses_then_continues_with_the_answer(monkeypatch):
    calls = []
    monkeypatch.setattr(workflow, "write_sql",
                        fake_writer("SELECT COUNT(*) FROM Invoice", ambiguous=True, calls=calls))
    result = workflow.ask("revenue?", "chinook", persistent=False)
    assert result.interrupt == {"type": "clarification", "question": "Which year?"}

    result = workflow.resume(result.thread_id, "2010", persistent=False)
    assert result.state.status == "success"
    assert "Clarification from the user: 2010" in calls[-1]["question"]


def test_follow_up_sees_previous_question_and_sql(monkeypatch):
    calls = []
    monkeypatch.setattr(workflow, "write_sql",
                        fake_writer("SELECT COUNT(*) FROM Customer WHERE Country = 'USA'", calls=calls))
    first = workflow.ask("How many US customers?", "chinook", persistent=False)
    workflow.ask("now by city", "chinook", thread_id=first.thread_id, persistent=False)

    memory = calls[-1]["conversation_text"]
    assert "How many US customers?" in memory and "Country = 'USA'" in memory


def test_new_thread_has_no_memory(monkeypatch):
    calls = []
    monkeypatch.setattr(workflow, "write_sql", fake_writer("SELECT 1", calls=calls))
    workflow.ask("first question", "chinook", persistent=False)
    workflow.ask("unrelated question", "chinook", persistent=False)  # no thread_id: new conversation
    assert calls[-1]["conversation_text"] == ""


def test_success_has_chart_and_insight(monkeypatch):
    monkeypatch.setattr(workflow, "write_sql",
                        fake_writer("SELECT BillingCountry, SUM(Total) AS revenue FROM Invoice GROUP BY 1"))
    state = workflow.ask("revenue by country", "chinook", persistent=False).state
    assert state.status == "success"
    assert state.chart_spec["chart_type"] == "bar" and state.insight == "test insight"


def test_eval_path_skips_the_reporter(monkeypatch):
    monkeypatch.setattr(workflow, "write_sql", fake_writer("SELECT COUNT(*) FROM Artist"))
    state = workflow.run_question("how many artists", "chinook")
    assert state.status == "success" and state.chart_spec is None and state.insight is None
