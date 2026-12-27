"""Streamlit "Evaluation" page: compare eval runs, see why questions fail,
and see the insight judge's scores. Reads everything through the API."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # see the note in app/ui/chat.py

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from app.tools.charts import AXIS, GRID, SERIES_COLOR, TEXT, TEXT_SECONDARY  # noqa: E402
from app.ui import api_client  # noqa: E402
from app.ui.api_client import ApiError  # noqa: E402

st.set_page_config(page_title="Evaluation", page_icon="📈", layout="wide")
st.title("Evaluation")
st.caption("Execution accuracy: the predicted SQL's result set must match the gold SQL's result set. "
           "No LLM grades SQL; the LLM judge below only scores insight quality.")

try:
    runs = api_client.eval_runs()
    judgements = api_client.eval_judgements()
except ApiError as error:
    st.error(str(error))
    st.stop()

if not runs:
    st.info("No eval runs yet. Run one with: uv run python -m eval.run_eval --config baseline --n 50")
    st.stop()


def short_model(label: str) -> str:
    return label.split("/")[-1].split(":")[-1]  # "groq:openai/gpt-oss-120b" -> "gpt-oss-120b"


table = pd.DataFrame(runs)
table["label"] = (table["config"] + " · " + table["model"].map(short_model) + " · " + table["question_set"]
                  + " · " + table["run_id"].str[:6])
complete = table[table["answered"] == table["planned"]]

# ----------------------------------------------------------------------------- comparison chart
st.subheader("Accuracy by configuration")
only_complete = st.toggle("Only complete runs", value=True,
                          help="Partial runs (stopped by a rate limit) answered fewer questions, "
                               "so their accuracy isn't comparable.")
shown = (complete if only_complete else table).iloc[::-1]  # oldest first = top-to-bottom story

figure = go.Figure(go.Bar(
    x=shown["accuracy_pct"], y=shown["label"], orientation="h",
    marker={"color": SERIES_COLOR, "cornerradius": 4},
    text=[f"{v:.1f}%" for v in shown["accuracy_pct"]], textposition="outside",
    textfont={"color": TEXT},
    customdata=shown[["answered"]].values,
    hovertemplate=("%{y}<br>accuracy: %{x:.1f}%<br>questions: %{customdata[0]}"
                   "<extra></extra>"),
))
figure.update_layout(template="plotly_white", height=90 + 40 * len(shown), showlegend=False,
                     margin={"l": 10, "r": 40, "t": 10, "b": 40}, font={"color": TEXT_SECONDARY}, bargap=0.3)
figure.update_xaxes(title="execution accuracy (%)", range=[0, 100], gridcolor=GRID, linecolor=AXIS)
figure.update_yaxes(autorange="reversed")
st.plotly_chart(figure, key="accuracy")
st.caption("With 50 questions, one question is 2 points and the 95% interval is about ±12 points. "
           "Compare two runs properly with: uv run python -m eval.compare RUN_A RUN_B")

# ----------------------------------------------------------------------------- table
st.subheader("All runs")
columns = {"run_id": "run", "config": "config", "model": "model", "answered": "answered",
           "planned": "planned", "question_set": "question set", "accuracy_pct": "accuracy %",
           "any_order_accuracy_pct": "any column order %", "first_attempt_pct": "1st attempt %",
           "avg_retries": "avg retries", "avg_latency_s": "latency (s)", "avg_tokens": "tokens/q",
           "avg_cost_usd": "cost/q ($)", "started_at": "started"}
st.dataframe(table[list(columns)].rename(columns=columns).round(
    {"accuracy %": 1, "any column order %": 1, "1st attempt %": 1, "avg retries": 2, "latency (s)": 1, "tokens/q": 0, "cost/q ($)": 5}),
    hide_index=True)

# ----------------------------------------------------------------------------- failure categories
st.subheader("Why questions fail")
run_id = st.selectbox("Run", table["run_id"], format_func=lambda r: table.set_index("run_id").loc[r, "label"])
counts = api_client.eval_categories(run_id)
failures = {category: n for category, n in counts.items() if category != "correct"}
if failures:
    categories = sorted(failures, key=failures.get)
    breakdown = go.Figure(go.Bar(x=[failures[c] for c in categories], y=categories, orientation="h",
                                 marker={"color": SERIES_COLOR, "cornerradius": 4},
                                 hovertemplate="%{y}: %{x} questions<extra></extra>"))
    breakdown.update_layout(template="plotly_white", height=80 + 40 * len(categories), showlegend=False,
                            margin={"l": 10, "r": 20, "t": 10, "b": 40}, font={"color": TEXT_SECONDARY})
    breakdown.update_xaxes(title="questions", gridcolor=GRID, linecolor=AXIS, dtick=1)
    st.plotly_chart(breakdown, key="categories")
    st.caption("`wrong_result` = valid SQL with a different answer than the gold SQL. "
               "The repair loop can't detect those.")
else:
    st.success("No failures in this run.")

# ----------------------------------------------------------------------------- insight judge
st.subheader("Insight quality (LLM judge)")
if judgements:
    st.dataframe(pd.DataFrame(judgements).rename(columns={
        "judge_run_id": "run", "n": "questions", "grounded_pct": "number check passed %"}), hide_index=True)
    st.caption("Scores are 1-5. The judge is lenient (same model family as the agent), so read the insights "
               "too; the README describes an error it missed.")
else:
    st.info("No judge runs yet: uv run python -m eval.insight_judge")
