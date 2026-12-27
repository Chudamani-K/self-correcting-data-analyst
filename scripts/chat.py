"""Chat with the agent in the terminal: follow-ups, clarifications and approvals.

    uv run python -m scripts.chat                 # Chinook, new conversation
    uv run python -m scripts.chat --db concert_singer
    uv run python -m scripts.chat --thread abc123 # continue a saved conversation

Try:
    > Which 5 countries have the most customers?
    > now show their total revenue too          (follow-up: uses the previous SQL)
    > Who are our best customers?               (vague: the agent may ask what "best" means)
Set LARGE_TABLE_ROWS=2000 in .env to see approval prompts on Chinook.

Everything is saved in data/checkpoints.sqlite under the thread id, so you
can quit and continue the same conversation later with --thread.
"""

import argparse
import time
from pathlib import Path

from app.graph.workflow import TurnResult, ask, failure_report, resume
from app.logging_setup import new_run_id, setup_logging
from app.tools.charts import ChartSpec, build_figure

CHART_DIR = Path("outputs/charts")


def save_chart(result: TurnResult) -> Path | None:
    """Rebuild the Plotly figure from the stored spec + rows and save it as HTML.

    include_plotlyjs="cdn" keeps the file ~10 KB instead of ~4 MB, but the page
    then needs internet access to load plotly.js when you open it.
    """
    state = result.state
    if not state.chart_spec or not state.result_preview or not state.result_preview.rows:
        return None
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    path = CHART_DIR / f"{result.thread_id[:8]}_{int(time.time())}.html"
    build_figure(ChartSpec(**state.chart_spec), state.result_preview).write_html(path, include_plotlyjs="cdn")
    return path


def show(result: TurnResult) -> None:
    state = result.state
    if state.sql_history:
        print("\n" + failure_report(state))
    if state.result_preview:
        preview = state.result_preview
        print(f"\nResult ({len(preview.rows)} rows{', truncated' if preview.truncated else ''}):")
        print("  " + " | ".join(preview.columns))
        for row in preview.rows[:10]:
            print("  " + " | ".join(str(v) for v in row))
    if state.insight:
        print(f"\nInsight: {state.insight}")
        if state.insight_grounded is False:
            print("  (the generated insight failed the number check, so this is a plain summary)")
    chart = save_chart(result)
    if chart:
        print(f"Chart ({state.chart_spec['chart_type']}): {chart.resolve()}")
    for message in state.errors:
        print(f"\n{message}")
    print(f"\n[{state.status} | tokens {state.usage.input_tokens + state.usage.output_tokens}]")


def handle_interrupts(result: TurnResult) -> TurnResult:
    """Keep answering the agent's questions until the run finishes."""
    while result.interrupt:
        if result.interrupt["type"] == "clarification":
            answer = input(f"\nAgent asks: {result.interrupt['question']}\nYour answer > ")
        else:
            print("\nThis query looks expensive:\n  " + "\n  ".join(result.interrupt["reasons"]))
            print("  " + result.interrupt["sql"].replace("\n", "\n  "))
            answer = input("Run it? [y/n] > ").strip().lower() in {"y", "yes"}
        result = resume(result.thread_id, answer)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="chinook")
    parser.add_argument("--thread", help="conversation id to continue")
    args = parser.parse_args()
    setup_logging(level="WARNING")  # keep the chat readable; details go to logs/app.jsonl

    thread_id = args.thread
    print(f"Database: {args.db}. Type a question, or 'quit'.")
    while True:
        question = input("\n> ").strip()
        if question.lower() in {"quit", "exit", ""}:
            break
        new_run_id()
        result = handle_interrupts(ask(question, args.db, thread_id))
        thread_id = result.thread_id
        show(result)
    if thread_id:
        print(f"\nConversation saved. Continue with: uv run python -m scripts.chat --thread {thread_id}")


if __name__ == "__main__":
    main()
