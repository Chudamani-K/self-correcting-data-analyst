"""The API over the REAL graph, offline: fake Writer + fake Reporter, in-memory checkpoints.

FastAPI's TestClient calls the app in-process (no server, no network).
"""

import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from app.config import get_settings
from app.graph import workflow
from tests.fakes import fake_reporter, fake_writer  # noqa: F401 (fake_reporter is a fixture)

client = TestClient(app)


@pytest.fixture(autouse=True)
def offline_graph(monkeypatch, fake_reporter):
    """Use one in-memory graph instead of data/checkpoints.sqlite."""
    memory_app = workflow.build_graph().compile(checkpointer=workflow.get_app(False).checkpointer)
    monkeypatch.setattr(workflow, "get_app", lambda persistent=True: memory_app)


def test_ask_returns_rows_chart_and_insight(monkeypatch):
    monkeypatch.setattr(workflow, "write_sql",
                        fake_writer("SELECT BillingCountry, SUM(Total) AS revenue FROM Invoice GROUP BY 1"))
    body = client.post("/ask", json={"question": "revenue by country", "db_id": "chinook"}).json()
    assert body["status"] == "success" and body["thread_id"]
    assert body["columns"] == ["BillingCountry", "revenue"] and len(body["rows"]) == 24
    assert body["chart_spec"]["chart_type"] == "bar" and body["insight"] == "test insight"
    assert body["sql_history"][0]["category"] == "ok"


def test_approval_pause_and_resume_over_http(monkeypatch):
    monkeypatch.setattr(get_settings(), "large_table_rows", 2000)
    monkeypatch.setattr(workflow, "write_sql", fake_writer("SELECT Name FROM Track WHERE Milliseconds > 0"))
    paused = client.post("/ask", json={"question": "long tracks"}).json()
    assert paused["interrupt"]["type"] == "approval" and paused["rows"] == []

    # A refreshed browser can find the pending question again.
    again = client.get(f"/threads/{paused['thread_id']}").json()
    assert again["interrupt"]["type"] == "approval"

    done = client.post("/resume", json={"thread_id": paused["thread_id"], "answer": True}).json()
    assert done["status"] == "success" and done["interrupt"] is None and len(done["rows"]) > 0


def test_clarification_over_http(monkeypatch):
    monkeypatch.setattr(workflow, "write_sql", fake_writer("SELECT 1", ambiguous=True))
    paused = client.post("/ask", json={"question": "revenue?"}).json()
    assert paused["status"] == "needs_clarification" and paused["interrupt"]["type"] == "clarification"

    bad = client.post("/resume", json={"thread_id": paused["thread_id"], "answer": True})
    assert bad.status_code == 422  # a clarification needs text
    done = client.post("/resume", json={"thread_id": paused["thread_id"], "answer": "in 2010"}).json()
    assert done["status"] == "success"


def test_resume_errors_are_clear():
    assert client.post("/resume", json={"thread_id": "nope", "answer": True}).status_code == 404


def test_resume_of_a_finished_run_is_rejected(monkeypatch):
    monkeypatch.setattr(workflow, "write_sql", fake_writer("SELECT COUNT(*) FROM Artist"))
    done = client.post("/ask", json={"question": "how many artists"}).json()
    response = client.post("/resume", json={"thread_id": done["thread_id"], "answer": True})
    assert response.status_code == 409


def test_unknown_and_unsafe_db_ids_are_rejected():
    assert client.post("/ask", json={"question": "x", "db_id": "nope"}).status_code == 404
    assert client.post("/ask", json={"question": "x", "db_id": "../../etc"}).status_code == 422


def test_databases_and_eval_endpoints():
    assert "chinook" in client.get("/databases").json()
    assert isinstance(client.get("/eval/runs").json(), list)
    assert client.get("/eval/runs/nope/categories").status_code == 404


def test_errors_carry_the_requests_run_id(monkeypatch):
    from app.llm import LLMQuotaExhaustedError

    def quota_gone(*args, **kwargs):
        raise LLMQuotaExhaustedError("quota used up")
    monkeypatch.setattr(workflow, "write_sql", quota_gone)
    response = client.post("/ask", json={"question": "anything"})
    assert response.status_code == 503
    assert response.json()["run_id"] == response.headers["X-Run-Id"] != "-"
