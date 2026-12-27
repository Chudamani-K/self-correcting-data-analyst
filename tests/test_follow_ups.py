"""Follow-up questions ("Break down THEIR invoice amounts by month").

Found in the real UI: after "top 3 customers by total invoice amount", the
follow-up returned all 59 customers. The Writer saw the earlier SQL but not who
"they" were, and nothing told it to keep the same entities.

The offline tests check what the Writer is GIVEN (memory + rules). The live test
at the bottom checks what the real model DOES with it; it needs Groq tokens, so
it only runs with:  $env:RUN_LIVE="1"; uv run pytest -q tests/test_follow_ups.py
"""

import os

import pytest

from app.agents import writer
from app.llm import StructuredResult
from app.graph import workflow
from app.tools.charts import choose_chart
from app.tools.db import QueryResult, run_query
from tests.fakes import fake_reporter, fake_writer  # noqa: F401 (fake_reporter is a fixture)

TOP3_SQL = """SELECT c.CustomerId, c.FirstName, c.LastName, SUM(i.Total) AS TotalAmount
FROM Customer c JOIN Invoice i ON c.CustomerId = i.CustomerId
GROUP BY c.CustomerId, c.FirstName, c.LastName ORDER BY TotalAmount DESC LIMIT 3;"""
TOP3_IDS = {6, 26, 57}  # Helena Holy, Richard Cunningham, Luis Rojas


@pytest.fixture
def in_memory_graph(monkeypatch, fake_reporter):
    app = workflow.build_graph().compile(checkpointer=workflow.get_app(False).checkpointer)
    monkeypatch.setattr(workflow, "get_app", lambda persistent=True: app)


def test_follow_up_sees_the_previous_rows_not_just_the_sql(monkeypatch, in_memory_graph):
    calls = []
    monkeypatch.setattr(workflow, "write_sql", fake_writer(TOP3_SQL, calls=calls))
    first = workflow.ask("Top 3 customers by total invoice amount", "chinook")
    workflow.ask("Break down their invoice amounts by month", "chinook", first.thread_id)

    memory = calls[1]["conversation_text"]
    assert "Helena" in memory and "Cunningham" in memory and "Rojas" in memory
    assert "LIMIT 3" in memory and "LIMIT 3;" not in memory  # ';' stripped so it can go in a CTE


def test_writer_prompt_has_the_follow_up_rules(monkeypatch):
    seen = {}

    def fake_invoke(schema, messages):
        seen["prompt"] = messages[-1].content
        return StructuredResult(parsed=None)
    monkeypatch.setattr(writer, "invoke_structured", fake_invoke)
    writer.write_sql("Break down their invoice amounts by month", "(schema)", [],
                     conversation_text="Q: top 3\nSQL: " + TOP3_SQL)
    assert "keep exactly the same entities" in seen["prompt"]
    assert "WITH previous AS" in seen["prompt"]


def test_the_cte_pattern_from_the_prompt_keeps_the_same_customers():
    """The SQL shape the rules ask for really restricts the result to the 3 customers."""
    sql = f"""WITH previous AS ({TOP3_SQL.rstrip(';')})
    SELECT i.CustomerId, strftime('%Y-%m', i.InvoiceDate) AS month, SUM(i.Total) AS amount
    FROM Invoice i WHERE i.CustomerId IN (SELECT CustomerId FROM previous)
    GROUP BY i.CustomerId, month"""
    result = run_query("chinook", sql, max_rows=1000, timeout_seconds=5)
    assert {row[0] for row in result.rows} == TOP3_IDS


def test_customer_by_month_is_one_line_per_customer():
    rows = [(6, "Helena", "2009-01", 1.98), (6, "Helena", "2009-02", 3.96),
            (26, "Richard", "2009-01", 5.94), (26, "Richard", "2009-02", 0.99)]
    spec = choose_chart(QueryResult(columns=["CustomerId", "FirstName", "month", "amount"], rows=rows,
                                    truncated=False))
    assert (spec.chart_type, spec.x, spec.y, spec.series) == ("line", "month", "amount", "FirstName")


def test_too_many_series_falls_back_to_a_table():
    rows = [(c, f"name{c}", m, 1.0) for c in range(20) for m in ("2009-01", "2009-02")]
    spec = choose_chart(QueryResult(columns=["CustomerId", "FirstName", "month", "amount"], rows=rows,
                                    truncated=False))
    assert spec.chart_type == "table"


@pytest.mark.skipif(os.environ.get("RUN_LIVE") != "1", reason="uses the real LLM; set RUN_LIVE=1")
def test_live_follow_up_keeps_the_top_3(monkeypatch, in_memory_graph):
    first = workflow.ask("Show me the top 3 customers by total invoice amount.", "chinook", auto_approve=True)
    follow = workflow.ask("Break down their invoice amounts by month.", "chinook", first.thread_id,
                          auto_approve=True)
    result = follow.state.result_preview
    sql = follow.state.sql_history[-1].sql
    columns = [c.lower() for c in result.columns]
    if "customerid" in columns:
        assert {row[columns.index("customerid")] for row in result.rows} == TOP3_IDS, sql
    else:  # the model may return names instead of ids
        names = ("Helena", "Richard", "Luis", "Holý", "Cunningham", "Rojas")
        assert all(any(n in " ".join(map(str, row)) for n in names) for row in result.rows), sql
