"""LLM judge for INSIGHT QUALITY only (never for SQL correctness).

    uv run python -m eval.insight_judge            # 10 Chinook questions
    uv run python -m eval.insight_judge --n 5

Why a judge here but not for SQL?
  SQL correctness has an exact, cheap, objective test: run the gold SQL and
  compare result sets (eval/metrics.py). An LLM judge would only add noise.
  "Is this insight faithful, relevant and clear?" has no such test, so a
  rubric-based judge is the practical option.

How it works: run the full agent on each question, then show the judge the
question, the rows, our precomputed facts and the insight, and ask for three
1-5 scores plus a list of unsupported claims. Scores go to data/app.db.

Limitations:
  * The judge is the same model family as the agent, so it may share its
    blind spots (self-preference bias). A different, stronger judge model is
    better; we use the configured one to stay free.
  * 10 questions is a smoke test, not a statistically strong measurement.
  * We also report our own deterministic number check ("grounded %"), which
    doesn't depend on any LLM. When the two disagree, read the insight yourself.
"""

import argparse
import logging
import sys

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from app.agents.insight_reporter import PREVIEW_ROWS, compute_facts
from app.config import get_settings
from app.graph.workflow import ask
from app.llm import LLMQuotaExhaustedError, invoke_structured
from app.logging_setup import new_run_id, setup_logging
from app.tools.charts import ChartSpec
from eval import store

logger = logging.getLogger(__name__)

# Typical business questions over Chinook, covering every chart type.
QUESTIONS = [
    "What is the total revenue?",
    "Which 5 countries have the most customers?",
    "What is the total revenue per year?",
    "Which 10 artists have the most tracks?",
    "How many tracks are there in each genre?",
    "Which sales support agent has the highest total sales?",
    "What is the average invoice total per country? Show the top 8.",
    "How does monthly revenue look in 2011?",
    "Which 5 albums are the longest in total minutes?",
    "How many customers does each employee support?",
]

JUDGE_PROMPT = """You grade a short data insight written for a business user.
You get the question, the query result rows, precomputed facts, and the insight.
Score each from 1 (bad) to 5 (excellent):
- faithful: every claim and number is supported by the rows/facts. Any invented
  number, wrong comparison, or claimed cause/trend not in the data -> 2 or lower.
- relevant: it answers the question that was asked. The insight is shown NEXT TO a chart
  or table of all the rows, so it should highlight, not repeat every value.
- clear: plain English, short, no SQL or technical jargon.
List the specific unsupported or wrong claims in `issues` (empty if none).
Judge only against the rows and facts given, not your own knowledge of the world.
A claim backed by a fact counts as supported even when its row is not in the preview."""


class Judgement(BaseModel):
    faithful: int = Field(ge=1, le=5)
    relevant: int = Field(ge=1, le=5)
    clear: int = Field(ge=1, le=5)
    issues: str = Field(default="", description="Unsupported or wrong claims; empty if none.")


def judge(question: str, state) -> Judgement | None:
    result = state.result_preview
    facts = compute_facts(result, ChartSpec(**state.chart_spec))
    rows = "\n".join(" | ".join(str(v) for v in row) for row in result.rows[:PREVIEW_ROWS])
    # The judge sees at most PREVIEW_ROWS rows, but the facts cover ALL rows. Say so,
    # or it marks a correct value from a row outside the preview as "unsupported".
    shown = (f"Rows (first {PREVIEW_ROWS} of {len(result.rows)}; the facts below cover all "
             f"{len(result.rows)} rows):" if len(result.rows) > PREVIEW_ROWS else "Rows:")
    content = (f"Question: {question}\n\nColumns: {' | '.join(result.columns)}\n{shown}\n{rows}\n\n"
               f"Facts:\n- " + "\n- ".join(facts) + f"\n\nInsight to grade:\n{state.insight}")
    out = invoke_structured(Judgement, [SystemMessage(JUDGE_PROMPT), HumanMessage(content)])
    return out.parsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=len(QUESTIONS))
    parser.add_argument("--db", default="chinook")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # LLM text may contain non-ASCII (e.g. thin spaces)
    setup_logging()
    judge_run_id = new_run_id()
    model = get_settings().llm_label

    for number, question in enumerate(QUESTIONS[:args.n], start=1):
        try:
            state = ask(question, args.db, allow_clarification=False, auto_approve=True, persistent=False).state
        except LLMQuotaExhaustedError as error:
            print(f"\nStopped after {number - 1} questions: {error}")
            break
        row = {"question": question, "sql": state.sql_history[-1].sql if state.sql_history else None,
               "insight": state.insight, "grounded_check": state.insight_grounded}
        if state.status == "success" and state.insight and state.result_preview and state.result_preview.rows:
            verdict = judge(question, state)
            if verdict:
                row.update(verdict.model_dump())
        store.save_judgement(judge_run_id, model, row)
        print(f"[{number}/{args.n}] {question}\n  insight: {state.insight}\n  "
              f"scores: faithful={row.get('faithful')} relevant={row.get('relevant')} "
              f"clear={row.get('clear')} grounded={row.get('grounded_check')}"
              + (f"\n  issues: {row['issues']}" if row.get("issues") else ""))

    summary = next((s for s in store.judgement_summaries() if s["judge_run_id"] == judge_run_id), None)
    if summary is None:
        return
    print(f"\nJudge run {judge_run_id} ({model}, n={summary['n']}): faithful {summary['faithful']}, "
          f"relevant {summary['relevant']}, clear {summary['clear']}, number check passed "
          f"{summary['grounded_pct']}%")


if __name__ == "__main__":
    main()
