"""Fake agents for offline tests of the real graph (no LLM calls)."""

import pytest

from app.agents.insight_reporter import ReportResult
from app.agents.writer import GraphWriterResult
from app.graph import workflow
from app.schemas import QueryPlan, WriterOutput
from app.tools.charts import choose_chart


def fake_writer(sql: str, ambiguous: bool = False, calls: list | None = None):
    """A Writer that always returns `sql` (or asks a clarifying question if ambiguous)."""
    def _write(question, schema_text, attempts, allow_clarification=True, conversation_text="",
               knowledge_text=""):
        if calls is not None:
            calls.append({"question": question, "conversation_text": conversation_text})
        is_ambiguous = ambiguous and allow_clarification
        plan = QueryPlan(steps=["test"], ambiguous=is_ambiguous,
                         clarifying_question="Which year?" if is_ambiguous else None)
        return GraphWriterResult(output=WriterOutput(plan=plan, sql="" if is_ambiguous else sql,
                                                     explanation="test"))
    return _write


@pytest.fixture
def fake_reporter(monkeypatch):
    """No LLM for the insight: chart rules are real, the sentence is fixed."""
    def _report(question, result):
        return ReportResult(chart_spec=choose_chart(result), insight="test insight", grounded=True)
    monkeypatch.setattr(workflow, "report", _report)
