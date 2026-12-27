"""Streamlit chat UI.

    uv run uvicorn app.api.main:app          # terminal 1: the API
    uv run python -m streamlit run app/ui/chat.py   # terminal 2: this UI

Streamlit re-runs the whole script on every interaction (a message, a button
click), so anything that must survive a re-run lives in `st.session_state`.
Here that's the conversation's thread_id and the list of turns already shown.

Everything the agent knows lives in the API's checkpointer, keyed by thread_id.
The UI keeps only what it needs to redraw the page.
"""

import sys
import uuid
from pathlib import Path

# `streamlit run` puts this file's folder on sys.path, not the project root,
# so `import app...` would fail. `python -m streamlit` adds the current folder;
# this line makes plain `streamlit run app/ui/chat.py` work too.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd  # noqa: E402  (installed with streamlit)
import streamlit as st  # noqa: E402

from app.tools.charts import ChartSpec, build_figure  # noqa: E402
from app.tools.db import QueryResult, unique_column_names  # noqa: E402
from app.ui import api_client  # noqa: E402
from app.ui.api_client import ApiError  # noqa: E402

st.set_page_config(page_title="Data Analyst Agent", page_icon="📊", layout="wide")

# ----------------------------------------------------------------------------- state

def new_conversation() -> None:
    st.session_state.turns = []      # [{"asked": text the user typed, "response": API response}]
    # The UI picks the thread id up front instead of waiting for the first answer.
    # Streamlit aborts a running script when the user sends another message, so
    # the first answer's response can be lost; with a fixed id, the follow-up
    # still lands in the same conversation and the agent still remembers.
    st.session_state.thread_id = uuid.uuid4().hex


if "turns" not in st.session_state:
    new_conversation()


def record(asked: str, response: dict, replace_last: bool = False) -> None:
    """Store an API response. A resumed run replaces the paused turn it continues."""
    st.session_state.thread_id = response["thread_id"]
    if replace_last:
        st.session_state.turns[-1]["response"] = response
    else:
        st.session_state.turns.append({"asked": asked, "response": response})


def call_api(action, *args) -> dict | None:
    """Run an API call with a spinner; show a friendly error instead of a traceback."""
    try:
        with st.spinner("Thinking… (exploring the schema, writing and checking SQL)"):
            return action(*args)
    except ApiError as error:
        st.error(str(error))
        return None


# ----------------------------------------------------------------------------- sidebar

with st.sidebar:
    st.header("Data Analyst Agent")
    try:
        dbs = api_client.databases()
    except ApiError as error:
        st.error(str(error))
        st.stop()
    db_id = st.selectbox("Database", dbs, index=dbs.index("chinook") if "chinook" in dbs else 0,
                         on_change=new_conversation,
                         help="Changing the database starts a new conversation.")
    st.button("New conversation", on_click=new_conversation, width="stretch")
    if st.session_state.thread_id:
        st.caption(f"Conversation id: `{st.session_state.thread_id}`")
    st.caption("Follow-ups like *now break that down by month* reuse the previous question's SQL.")

# ----------------------------------------------------------------------------- one turn


def show_attempts(response: dict) -> None:
    if response.get("plan"):
        st.markdown("**Plan**")
        for step in response["plan"]["steps"]:
            st.markdown(f"- {step}")
    for number, attempt in enumerate(response["sql_history"], start=1):
        ok = attempt["category"] == "ok"
        st.markdown(f"**Attempt {number}** · {'✅' if ok else '⚠️'} `{attempt['category']}`"
                    + (f" · {attempt['row_count']} rows" if attempt.get("row_count") is not None else ""))
        st.code(attempt["sql"], language="sql")
        if attempt.get("error"):
            st.markdown(f"*Problem:* {attempt['error']}")
        if attempt.get("diagnosis"):
            st.markdown(f"*Debugger's fix:* {attempt['diagnosis']['fix_instruction']}")
    usage = response["usage"]
    st.caption(f"Retries: {response['retry_count']} · tokens: {usage['input_tokens'] + usage['output_tokens']:,}")


def show_answer(index: int, response: dict) -> None:
    for message in response["errors"]:
        st.warning(message)
    if response.get("insight"):
        st.markdown(response["insight"])
    # "table" charts are skipped here: the Data tab below already shows the rows.
    if response["rows"] and response.get("chart_spec") and response["chart_spec"]["chart_type"] != "table":
        result = QueryResult(columns=response["columns"], rows=[tuple(r) for r in response["rows"]],
                             truncated=response["truncated"])
        figure = build_figure(ChartSpec(**response["chart_spec"]), result)
        st.plotly_chart(figure, key=f"chart_{index}")

    data_tab, sql_tab = st.tabs(["Data", "SQL and attempts"])
    with data_tab:
        if response["rows"]:
            # unique_column_names: the API already de-duplicates; this guards old saved answers.
            st.dataframe(pd.DataFrame(response["rows"], columns=unique_column_names(response["columns"])),
                         hide_index=True)
            if response["truncated"]:
                st.caption(f"Showing the first {len(response['rows'])} rows (row limit reached).")
        else:
            st.caption("No rows.")
    with sql_tab:
        show_attempts(response)


def show_pending(response: dict) -> None:
    """The run is paused: ask the user (clarification) or ask for approval."""
    pending = response["interrupt"]
    if pending["type"] == "clarification":
        st.info(f"**I need a detail before I can answer:** {pending['question']}\n\n"
                "Type your answer in the box below.")
        return
    st.warning("**This query looks expensive. Run it?**\n\n- " + "\n- ".join(pending["reasons"]))
    st.code(pending["sql"], language="sql")
    run_col, cancel_col, _ = st.columns([1, 1, 4])
    if run_col.button("Run it", type="primary", key="approve"):
        result = call_api(api_client.resume, response["thread_id"], True)
        if result:
            record("", result, replace_last=True)
            st.rerun()
    if cancel_col.button("Cancel", key="reject"):
        result = call_api(api_client.resume, response["thread_id"], False)
        if result:
            record("", result, replace_last=True)
            st.rerun()


# ----------------------------------------------------------------------------- page

st.title("Ask your data")
st.caption(f"Database: **{db_id}**. Answers come with the SQL that produced them.")

for index, turn in enumerate(st.session_state.turns):
    with st.chat_message("user"):
        st.markdown(turn["asked"])
    with st.chat_message("assistant"):
        if turn["response"]["interrupt"]:
            show_pending(turn["response"])
        else:
            show_answer(index, turn["response"])

last = st.session_state.turns[-1]["response"] if st.session_state.turns else None
waiting_for = last["interrupt"]["type"] if last and last["interrupt"] else None

if waiting_for == "approval":
    st.chat_input("Answer the approval prompt above first", disabled=True)
elif waiting_for == "clarification":
    if answer := st.chat_input("Your answer"):
        result = call_api(api_client.resume, last["thread_id"], answer)
        if result:
            st.session_state.turns[-1]["asked"] += f"\n\n*Clarified:* {answer}"
            record("", result, replace_last=True)
            st.rerun()
elif question := st.chat_input("e.g. Which 5 countries have the most customers?"):
    result = call_api(api_client.ask, question, db_id, st.session_state.thread_id)
    if result:
        record(question, result)
        st.rerun()
