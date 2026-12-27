"""Ask the agent one question from the command line and see every step.

    uv run python -m scripts.ask "Which 5 artists have the most tracks?"
    uv run python -m scripts.ask "How many singers do we have?" --db concert_singer

One-shot and non-interactive (no clarification questions, expensive queries
auto-approved). For follow-ups, clarifications and approvals use scripts.chat.
"""

import argparse

from app.graph.workflow import failure_report, run_question
from app.logging_setup import new_run_id, setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--db", default="chinook", help="db_id (default: chinook)")
    args = parser.parse_args()

    setup_logging()
    run_id = new_run_id()
    state = run_question(args.question, args.db)

    print(f"\nRun {run_id} | status: {state.status} | retries: {state.retry_count} | "
          f"tokens: {state.usage.input_tokens} in / {state.usage.output_tokens} out")
    if state.plan:
        print("\nPlan:\n  - " + "\n  - ".join(state.plan.steps))
    print("\nAttempts:\n" + (failure_report(state) or "  (none)"))
    if state.clarification_needed:
        print(f"\nThe agent asks: {state.clarification_needed}")
    if state.result_preview:
        preview = state.result_preview
        print(f"\nResult ({len(preview.rows)} rows{', truncated' if preview.truncated else ''}):")
        print("  " + " | ".join(preview.columns))
        for row in preview.rows[:10]:
            print("  " + " | ".join(str(v) for v in row))
    for message in state.errors:
        print(f"\nNote: {message}")


if __name__ == "__main__":
    main()
