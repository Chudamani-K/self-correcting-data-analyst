"""Write the latest eval numbers into README.md, so the README never goes stale.

    uv run python -m eval.readme_table

It replaces the text between these two markers in README.md:
    <!-- results:start -->  ...  <!-- results:end -->

For each (config, model) it shows the most complete run (ties: the newest).
A run that hasn't answered all its questions is labelled "partial" so nobody
mistakes 3 questions for a result. The Gemini run is skipped: it was stopped by
a free-tier limit after 11 questions and is kept in the database only as a record.
"""

import re
from pathlib import Path

from eval import store
from eval.scores import run_scores

README = Path(__file__).resolve().parent.parent / "README.md"
START, END = "<!-- results:start -->", "<!-- results:end -->"
CONFIG_ORDER = ["baseline", "explorer", "explorer_profiled", "debugger", "full"]
CONFIG_LABEL = {
    "baseline": "1. One-shot baseline",
    "explorer": "2. + Schema Explorer",
    "explorer_profiled": "2b. + data-quirk notes (Rec. 2)",
    "debugger": "3. + Debugger loop",
    "full": "4. + Few-shot and glossary",
}


def best_runs(runs: list[dict]) -> list[dict]:
    """Every complete run, so repeat runs of one config are all visible (their
    difference IS the run-to-run noise). A partial run is shown only while its
    (question set, config, model) has no complete run yet."""
    complete = {(r.get("question_set", ""), r["config"], r["model"])
                for r in runs if r["answered"] >= r["planned"]}
    shown = [r for r in runs if r["answered"] >= r["planned"]
             or (r.get("question_set", ""), r["config"], r["model"]) not in complete]
    return sorted(shown, key=lambda r: (r.get("question_set", ""), r["model"],
                                        CONFIG_ORDER.index(r["config"]) if r["config"] in CONFIG_ORDER else 99,
                                        r.get("started_at", "")))


def _pct(value: float | None) -> str:
    return "" if value is None else f"{value:.1f}%"


def results_markdown(runs: list[dict]) -> str:
    lines = ["| Config | Model | Question set | Questions | Execution accuracy (strict) | Any column order "
             "| Strict, excl. audited | First attempt | Avg retries | Latency (s) | Tokens / q | Run |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in best_runs(runs):
        if r["model"].startswith("gemini:"):
            continue
        done = f"{r['answered']}/{r['planned']}"
        if r["answered"] < r["planned"]:
            done += " (partial)"
        extra = run_scores(r)
        excl = f"{_pct(extra['strict_excl_pct'])} ({r['answered'] - extra['n_audited']} q)"             if extra["n_audited"] and extra["strict_excl_pct"] is not None else ""
        lines.append(
            f"| {CONFIG_LABEL.get(r['config'], r['config'])} | {r['model'].split('/')[-1]} "
            f"| {r.get('question_set', '')} | {done} "
            f"| {_pct(r['accuracy_pct'])} | {_pct(extra['any_order_pct'])} | {excl} "
            f"| {_pct(r['first_attempt_pct'])} | {r['avg_retries'] or 0:.2f} "
            f"| {r['avg_latency_s'] or 0:.1f} | {r['avg_tokens'] or 0:.0f} | `{r['run_id']}` |")
    judges = store.judgement_summaries()
    if judges:
        j = max(judges, key=lambda row: (row["n"], row["started_at"]))
        lines += ["", f"Insight quality (LLM judge `{j['judge_run_id']}`, {j['n']} Chinook questions, "
                      f"1-5 scale): faithful {j['faithful']}, relevant {j['relevant']}, clear {j['clear']}; "
                      f"numbers check passed on {j['grounded_pct']}%."]
    return "\n".join(lines)


def update_readme(text: str, table: str) -> str:
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.DOTALL)
    if not pattern.search(text):
        raise SystemExit(f"README.md has no {START} ... {END} markers")
    return pattern.sub(lambda _: f"{START}\n{table}\n{END}", text)


def main() -> None:
    table = results_markdown(store.run_summaries())
    README.write_text(update_readme(README.read_text(encoding="utf-8"), table), encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
