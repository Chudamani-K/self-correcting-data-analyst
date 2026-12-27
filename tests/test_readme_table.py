"""The README results table: picks the right run per config and labels partial runs."""

from eval.readme_table import best_runs, results_markdown, update_readme


def _run(run_id, config, answered, planned=50, model="groq:openai/gpt-oss-120b", acc=70.0):
    return {"run_id": run_id, "config": config, "model": model, "answered": answered, "planned": planned,
            "accuracy_pct": acc, "first_attempt_pct": None, "avg_retries": 0, "avg_latency_s": 12,
            "avg_tokens": 800}


def test_most_complete_run_wins_and_configs_are_in_order():
    runs = [_run("new_partial", "baseline", 3), _run("full", "full", 50), _run("old_done", "baseline", 50)]
    assert [r["run_id"] for r in best_runs(runs)] == ["old_done", "full"]


def test_partial_runs_are_labelled_and_gemini_is_skipped(monkeypatch):
    monkeypatch.setattr("eval.readme_table.store.judgement_summaries", lambda: [])
    table = results_markdown([_run("p", "full", 3), _run("g", "baseline", 11, model="gemini:x")])
    assert "3/50 (partial)" in table and "gemini" not in table


def test_only_the_text_between_markers_changes():
    text = "intro\n<!-- results:start -->\nold\n<!-- results:end -->\noutro"
    assert update_readme(text, "NEW") == "intro\n<!-- results:start -->\nNEW\n<!-- results:end -->\noutro"
