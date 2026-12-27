# Self-Correcting Data Analyst Agent

Ask a question about a database in plain English and get back the SQL, a chart
and a short insight. Four agents work in a LangGraph workflow: they explore the
schema, plan and write SQL, run it read-only and repair failures, and report the
result. A human approves expensive queries and answers clarifying questions.

Quality is measured with an eval harness on Spider: execution accuracy against
gold SQL, with the same questions for each configuration and the results stored
in SQLite.

<img src="docs/screenshots/answer.png" alt="A question answered with a chart, plan and SQL" width="700">

**Status:** four configurations evaluated on 50 Spider dev questions, and data-quirk notes tested on 200 held-out questions.

---

## Quick start (Windows, PowerShell)

```powershell
uv sync                                        # create .venv and install dependencies
copy .env.example .env                         # then put your GROQ_API_KEY in .env
uv run python -m scripts.download_data         # Chinook + Spider (~210 MB)
uv run python -m scripts.check_llm             # confirm the key and model work
uv run pytest -q                               # offline tests (no LLM calls)
```

**Run the app (two terminals):**

```powershell
uv run uvicorn app.api.main:app                # API on http://127.0.0.1:8000 (docs at /docs)
```
```powershell
uv run python -m streamlit run app/ui/chat.py  # UI on http://localhost:8501
```

**Command line instead of the UI:** `uv run python -m scripts.chat` (it saves charts to `outputs/charts/`).

**Run the eval:**

```powershell
uv run python -m eval.run_eval --config baseline --n 50   # configs: baseline, explorer, debugger, full
```
```powershell
uv run python -m eval.report --failures                   # print results and wrong answers
```
```powershell
uv run python -m eval.compare RUN_A RUN_B                 # paired comparison of two runs
```
```powershell
uv run python -m eval.readme_table                        # refresh the results table below
```

Groq (`openai/gpt-oss-120b`) is the default LLM provider. OpenRouter and Gemini
can be chosen with `LLM_PROVIDER` in `.env`.

---

## Architecture

```mermaid
flowchart TD
    UI["Streamlit UI<br/>chat, SQL and attempts, chart, eval page"] -->|HTTP| API["FastAPI<br/>/ask, /resume, /threads, /eval"]
    API --> G

    subgraph G["LangGraph workflow (AgentState, SQLite checkpointer, one thread per conversation)"]
        E["1. Schema Explorer<br/>schema summary + retrieval"] --> W["2. Query Planner/Writer<br/>plan + SQL"]
        W -->|ambiguous| C{{"Clarify<br/>interrupt: ask the user"}}
        C --> W
        W -->|no SQL after re-prompt| X["Give up<br/>report listing attempts"]
        W -->|SQL| A{{"Approval check<br/>EXPLAIN QUERY PLAN + heuristics"}}
        A -->|expensive: interrupt, user rejects| R["Rejected"]
        A -->|cheap, or approved| EX["3a. Executor<br/>validate, run read-only, classify"]
        EX -->|ok| RP["4. Insight Reporter<br/>chart + grounded insight"]
        EX -->|failure, retries left| D["3b. Debugger<br/>diagnosis + fix instruction"]
        D --> W
        EX -->|retry cap reached| X
    end

    E -.-> CH[("ChromaDB<br/>schema tables, few-shot examples, glossary")]
    EX -.-> DB[("Target SQLite DB<br/>opened mode=ro")]
    G -.-> CP[("data/checkpoints.sqlite<br/>conversation memory + paused runs")]
    EVAL["eval harness"] -.-> APPDB[("data/app.db<br/>eval runs, results, judge scores")]
    API -.-> APPDB
```

**One question, step by step:**

1. **Explore.** Build a compact `SchemaSummary` of tables, columns, keys and
   three example values per column. For schemas with more than 10 tables, only
   the top-k relevant tables and their foreign-key neighbours are included. In
   the app, this step also retrieves glossary definitions and solved examples.
2. **Write.** The LLM returns a short `QueryPlan` and the SQL, grounded only in
   the summary. An ambiguous question gets a clarifying question instead.
   Follow-ups see the last 3 turns (question, SQL, first 10 result rows).
3. **Approve.** `EXPLAIN QUERY PLAN` plus row counts flag a query as expensive,
   and the graph pauses for approval, when either is true:
   - it does a full scan of a table with 100k or more rows;
   - it joins 3 or more tables with no `WHERE` filter, and those tables have
     100k or more rows in total or there are 5 or more of them.
4. **Execute.** sqlglot checks that the SQL is exactly one `SELECT`. It runs on a
   read-only connection with a row cap and a timeout, and the result is
   classified as `ok`, `syntax_error`, `unknown_column_or_table`,
   `empty_result`, `implausible_result`, `timeout`, `unsafe` or
   `execution_error`.
5. **Diagnose.** On failure, the Debugger writes a concrete fix instruction and
   the Writer tries again, at most 3 times. After that, a failure report lists
   every attempt.
6. **Report.** Rules pick the chart, and the numbers in the insight are checked
   against the data. If the check fails, a template insight is used.

`AgentState` (`app/graph/state.py`) is one Pydantic model, and routing is three
pure functions (`app/graph/routing.py`). `interrupt()` saves a paused run in the
SQLite checkpointer, and `POST /resume` continues it by thread ID, also after a
browser refresh.

---

## The four agents

| Agent | File | Uses the LLM? | Input → output |
|---|---|---|---|
| Schema Explorer | `app/agents/schema_explorer.py` | No | question, db → `SchemaSummary` (+ retrieved tables) |
| Query Planner/Writer | `app/agents/writer.py` | Yes | question, summary, history, attempts → `WriterOutput` (`QueryPlan` + SQL, or a clarifying question) |
| Executor/Debugger | `app/agents/executor_debugger.py` | Execution: no. Diagnosis: yes | SQL → result + category; failed attempt → `Diagnosis` |
| Insight Reporter | `app/agents/insight_reporter.py` + `app/tools/charts.py` | Insight text only | rows → `ChartSpec`, Plotly figure, insight |

Schema inspection and chart choice use no LLM, because deterministic code is
cheaper and easier to test.

---

## Safety and error handling

| Risk | Protection | Where | Test |
|---|---|---|---|
| Writes / DDL | DB opened with `?mode=ro` URI: SQLite itself refuses writes | `app/tools/db.py` | `test_db_readonly.py` |
| Non-SELECT or stacked statements | sqlglot parse: exactly one statement, root must be SELECT/UNION/CTE; `DELETE ... RETURNING` inside a CTE rejected; PRAGMA, ATTACH, VACUUM rejected | `app/tools/sql_safety.py` | `test_sql_safety.py` |
| Huge results | `LIMIT max_rows+1` added when missing, **and** `fetchmany(max_rows+1)` so a model-written `LIMIT 100000` is still capped | `sql_safety.py`, `db.py` | `test_db_safety.py` |
| Slow queries | SQLite progress handler aborts after `query_timeout_seconds` (10 s) | `db.py` | `test_db_safety.py` |
| Extensions | `load_extension` is disabled in Python's sqlite3, so the call fails | `db.py` | `test_db_safety.py` |
| Expensive queries | Human approval interrupt | `app/tools/query_cost.py` | `test_interrupts_memory.py`, `test_wide_results.py` |
| LLM rate limits / 5xx | Rate limiter + exponential backoff with jitter (`llm_max_attempts`) | `app/llm.py` | `test_llm_errors.py` |
| Daily quota used up | Raised as `LLMQuotaExhaustedError`: no pointless retries; API returns 503; eval stops cleanly and can `--resume` | `app/llm.py`, `eval/run_eval.py` | `test_llm_errors.py` |
| Structured output fails to parse | Re-prompt once with the parse error, then fail gracefully | `app/llm.py` | `test_llm_errors.py` |
| Invented numbers in insights | Every number and scale word in the insight must match the data, else a template insight | `insight_reporter.py` | `test_insight_reporter.py` |
| Untraceable errors | Every log line carries the run ID; JSON log file in `logs/`; API returns the run ID in `X-Run-Id` and in error bodies; user-facing messages are non-technical | `app/logging_setup.py`, `app/api/main.py` | `test_api.py` |

---

## Retrieval (RAG): where it is used, and why

All three retrieval parts share one persistent Chroma store (`data/chroma/`) and
a local embedding model (all-MiniLM-L6-v2), so embeddings need no API key.

| Component | What is embedded | How results are picked | Purpose |
|---|---|---|---|
| Schema retrieval (`app/rag/schema_index.py`) | One document per table: name, columns, FK targets. Metadata `db_id` | Top-5 tables filtered by `db_id`, plus foreign-key neighbours; only for schemas with more than 10 tables | Large schemas don't fit, or distract. Measured: 100% of gold tables retrieved on Spider dev (`eval/retrieval_eval.py`) |
| Few-shot examples (`app/rag/examples.py`) | Question text; SQL as metadata | Top-3. Curated examples for Chinook; Spider *train* examples (other databases) for Spider | Show SQL patterns for the question's shape |
| Business glossary (`app/rag/glossary.py`) | Term + aliases (not the long definition); definition as metadata | Only entries with cosine distance ≤ 0.55, max 3 | Map "revenue" or "active customer" to agreed column logic |

**Why Chroma and not FAISS.** Chroma has metadata filtering built in
(`where={"db_id": ...}`), so one collection serves every database, and it
persists documents, metadata and vectors with no extra code. FAISS is faster, but
filtering and persistence would be code to write, and speed doesn't matter at a
few thousand vectors.

**No leakage in the eval.** Spider train and dev use disjoint databases (140 vs
20, checked by a test), the 6 train questions whose text equals a dev question
are never indexed, and eval questions are never added to the example pool. There
is no Spider glossary, because writing one after reading the eval questions would
leak answers, so on Spider config 4 measures few-shot retrieval only.

**Hybrid BM25 + dense:** not used. It is only worth adding if an ablation shows a
gain, and dense retrieval already reaches 100% table recall on Spider dev.

---

## Evaluation and results

**Metric: execution accuracy.** `eval/metrics.py` runs the predicted and gold SQL
on the same database and compares the result sets: rows as a multiset, order only
when the gold SQL has `ORDER BY`, numbers after rounding. An LLM is never used to
judge SQL correctness.

- **Strict** (the headline): columns must come in the gold's order.
- **Any column order**: Spider's official rule, re-scored from the stored SQL by
  `eval/rescore.py`.
- **Excluding audited**: leaves out the 14 questions that
  `eval/data/gold_audit.json` flags as broken or ambiguous gold. It is a
  diagnostic, not the accuracy.

Two runs are compared *paired*, on the same questions, with McNemar's exact test
(`eval/compare.py`). See [docs/measurement.md](docs/measurement.md).

**Data.** 50 questions drawn once from Spider dev with a fixed seed. The
[error analysis](docs/error_analysis.md) read every failure in this set, so it is
now only a regression check. New changes are built on a **tune** split (100
questions) and judged once on a **test** split (200), both disjoint from the 50.
The files in `eval/data/` and `eval/results/` contain questions and gold SQL from
the [Spider](https://yale-lily.github.io/spider) dataset (Yu et al., 2018),
licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

**The four configurations** (`eval/configs.py`):

1. `baseline`: raw DDL in the prompt, one LLM call, no repair.
2. `explorer`: the Schema Explorer summary (keys, example values, retrieval on schemas with more than 10 tables) instead of raw DDL.
3. `debugger`: the full LangGraph loop (plan → execute → diagnose → repair, max 3 retries).
4. `full`: config 3 plus few-shot and glossary retrieval.

Per-run and per-question results are in [eval/results/](eval/results/) as CSV.
The time stored per question is wall-clock time including rate-limiter waiting,
so it is not a latency benchmark.

<!-- results:start -->
| Config | Model | Question set | Questions | Execution accuracy (strict) | Any column order | Strict, excl. audited | First attempt | Avg retries | Tokens / q | Run |
|---|---|---|---|---|---|---|---|---|---|---|
| 1. One-shot baseline | gpt-oss-120b | sample_50 | 50/50 | 72.0% | 74.0% | 91.7% (36 q) |  | 0.00 | 770 | `fb009f5d42d8` |
| 1. One-shot baseline | gpt-oss-120b | sample_50 | 50/50 | 74.0% | 74.0% | 94.4% (36 q) |  | 0.00 | 770 | `a862954300f3` |
| 2. + Schema Explorer | gpt-oss-120b | sample_50 | 50/50 | 72.0% | 72.0% | 94.4% (36 q) |  | 0.00 | 1034 | `1c1a2fcc0ed7` |
| 3. + Debugger loop | gpt-oss-120b | sample_50 | 50/50 | 66.0% | 66.0% | 88.9% (36 q) | 70.0% | 0.04 | 1330 | `e5e64f4749a6` |
| 4. + Few-shot and glossary | gpt-oss-120b | sample_50 | 50/50 | 64.0% | 64.0% | 88.9% (36 q) | 64.0% | 0.00 | 1445 | `a5db2940c579` |
| 1. One-shot baseline | gpt-oss-20b | sample_50 | 50/50 | 72.0% | 74.0% | 86.1% (36 q) |  | 0.00 | 826 | `b3461011b4c2` |
| 3. + Debugger loop | gpt-oss-20b | sample_50 | 50/50 | 68.0% | 70.0% | 88.9% (36 q) | 71.4% | 0.02 | 1275 | `eea94f90687d` |
| 2. + Schema Explorer | gpt-oss-120b | test | 200/200 | 74.0% | 76.0% |  |  | 0.00 | 1080 | `976f11f8986c` |
| 2. + Schema Explorer | gpt-oss-120b | test | 200/200 | 75.5% | 77.5% |  |  | 0.00 | 1074 | `4355f9fadb75` |
| 2b. + data-quirk notes | gpt-oss-120b | test | 200/200 | 72.5% | 75.0% |  |  | 0.00 | 1244 | `c453453d5c02` |
| 2b. + data-quirk notes | gpt-oss-120b | test | 200/200 | 72.5% | 75.0% |  |  | 0.00 | 1273 | `cb6a2867ba86` |
| 2. + Schema Explorer | gpt-oss-120b | tune | 100/100 | 74.0% | 80.0% |  |  | 0.00 | 1117 | `ef33276c49a3` |
| 2b. + data-quirk notes | gpt-oss-120b | tune | 100/100 | 72.0% | 78.0% |  |  | 0.00 | 1271 | `c40e0b795f0a` |

Insight quality (LLM judge `e89d12b18f3d`, 10 Chinook questions, 1-5 scale): faithful 4.7, relevant 4.7, clear 5.0; numbers check passed on 100.0%.
<!-- results:end -->

**What the numbers say:**

- **The agent stack did not beat the one-shot baseline on this sample.**
  - Both models made **zero** SQL errors in the baseline. Every failure was
    *semantic*, and a repair loop can only fix errors it can detect: it fired on
    2 of 50 questions with 120b and 1 of 50 with 20b.
  - Some gold SQL is wrong. On `flight_2`, values have a leading space
    (`' APG'`). The Debugger trimmed it to fix an empty result, which no longer
    matches the gold SQL, so final accuracy (66%) is below first-attempt accuracy
    (70%).
  - 50 questions is a small, noisy sample. The 95% confidence interval on 72% is
    about ±12 points, the unchanged baseline gave 72% and 74%, and paired McNemar
    tests find no config different from another (baseline vs full is 5 against 1
    discordant questions, p = 0.22, and 3 of those 5 are audited `flight_2`
    defects).
  - Few-shot retrieval (config 4) scored 64% vs 66%: only 3 of 50 answers changed
    (1 gained, 2 lost), at about 9% more tokens per question (1,445 vs 1,330).
- **Data-quirk notes and join paths showed no gain in the planned test
  evaluation**, so they stay off (`SCHEMA_PROFILE=false`). On the 200 held-out
  questions, each arm run twice, the plain summary scored 74.0% and 75.5% against
  72.5% and 72.5% with the notes (McNemar p = 0.55 and 0.15). The questions lost
  are on `flight_2`, where the model trims the padded airport codes and the gold
  SQL does not. On the other databases the notes are 1 to 2 points ahead, but
  that split was chosen after seeing the results and is not significant. Details:
  [docs/schema_profile.md](docs/schema_profile.md).
- **What the other parts are designed for** (design intent; the benefit was not
  measured):
  - large schemas: table retrieval;
  - unfamiliar schemas, where unknown-column errors are common: the repair loop;
  - ambiguous questions: clarification;
  - expensive queries: approval;
  - business vocabulary: the glossary.
- **Insight judge** (it reads only the insight, never the SQL): 4.7 faithful,
  4.7 relevant and 5.0 clear over 10 Chinook questions, and the number check
  passed on all 10. Averages are a weak signal: one insight named the wrong
  employee ("Jane Adams" for Jane Peacock), which a number check cannot catch,
  and an earlier run (`f0f8ea159ea1`) averaged well while its insights included
  an invented "million".

---

## Design decisions and alternatives considered

| Decision | Chosen | Simpler or common alternative | Why this choice |
|---|---|---|---|
| Orchestration | LangGraph with typed state | Plain Python `while` loop | Interrupts that survive a restart (checkpointer), resume by thread ID, and conversation memory come built in; a plain loop would need all three hand-written. The trade-off is a framework to learn. |
| State | One Pydantic `AgentState` | `TypedDict` | Validation and defaults; the API reuses the same models. |
| Number of agents | 4, two of them mostly code | One LLM with tools (ReAct) | Each step can be tested and measured on its own; a ReAct agent decides its own steps, which is harder to evaluate and to bound in cost. |
| Failure detection | Rule-based categories + plausibility checks | Ask the LLM "is this right?" | Rules are free, fast and deterministic; the LLM only writes the fix instruction. |
| Retry cap | 3, plus "two equal empty results = accept" | Retry until success | Bounded cost; some questions really have empty answers. |
| Expensive-query check | `EXPLAIN QUERY PLAN` + row counts | Only a row LIMIT | LIMIT doesn't stop a slow full scan or a huge join *before* it runs. |
| Validation | sqlglot AST checks | Regex for `DROP`/`DELETE` | Regex misses `WITH ... DELETE`, comments, and stacked statements; a parser sees the real structure. Read-only mode stays as a second layer. |
| Chart choice | Rules on column types and shape | Ask the LLM for a chart spec | Same data gives the same chart; no tokens; easy to test. |
| Insight grounding | Number + scale-word check against computed facts, template fallback | Trust the LLM / use an LLM judge at runtime | A judge on every answer doubles cost; a check is free and catches the failures we actually saw. |
| Memory | Checkpointer thread + last 3 turns (question, SQL, 10 sample rows) | Vector memory of all chats | Follow-ups need the *last* answer, not a similar old one. |
| LLM provider | Groq `gpt-oss-120b` (Gemini kept as an option) | Gemini (the original choice) | Gemini's free tier for the newest model allowed 20 requests/day, which stopped the first eval at 11/50. Groq's free tier allows 1K requests/day. Switching is one setting. |
| Vector store | Chroma | FAISS | See the RAG section: metadata filters and persistence built in. |
| Embeddings | Local MiniLM | Gemini/OpenAI embeddings | Free, offline, fast enough; 100% table recall already. |
| Storage | SQLite for checkpoints, eval and app data | Postgres | No server to run; the whole project is files. |
| API style | Sync `def` endpoints | `async def` | The graph and SQLite are synchronous; FastAPI runs sync endpoints in a thread pool, so nothing blocks. |
| UI | Streamlit calling the API over HTTP | Streamlit calling the graph directly | Keeps one backend; the UI could be replaced without touching the agents. |

---

## Limitations

- **Noisy measurement, imperfect gold.** An unchanged config moves 1 to 2
  questions between runs, and 14 of the 50 gold answers are broken or ambiguous.
  The fresh splits are deliberately not audited.
- **Small eval on an easy benchmark.** The four configurations are compared on 50
  Spider dev questions; only config 2 (with and without data-quirk notes) was run
  on the 200-question test split. BIRD dev was verified as downloadable but not
  used, and the glossary was not measured on Spider.
- **Spider's gold SQL does not handle dirty data.** Trimming padded codes on
  `flight_2` is right for a user, but the benchmark marks it incorrect. The
  Debugger is told never to change filter values the user asked for, but it can
  still over-correct.
- **Insight grounding checks numbers and scale words only.** A swapped name, or a
  correct number given the wrong cause, still passes.
- **Free-tier limits.** Groq gives 200K tokens a day per model, roughly one
  50-question run of a graph config. A paid key (about $0.0005 per question at
  the logged prices) removes this.
- **Narrow scope.** The glossary is hand-written for Chinook ("active customer =
  an invoice in the last 12 months of the data" is a project assumption), the
  expensive-query rules are SQLite-specific with simple thresholds, and the API
  has no authentication: it is built for a single local user.

---

## Project layout

```
app/
  config.py            settings (pydantic-settings, .env)
  logging_setup.py     one logger per module, run ID on every line, JSON log file
  llm.py               provider choice, rate limit, backoff, structured-output fallback
  schemas.py           Pydantic models shared by agents (SchemaSummary, QueryPlan, Diagnosis, ...)
  agents/              the 4 agents
  graph/               AgentState, nodes (workflow.py) and routing rules (routing.py)
  tools/               db.py (read-only), sql_safety.py, query_cost.py, charts.py, column_profile.py
  rag/                 chroma.py, schema_index.py, examples.py, glossary.py, curated/*.json
  api/                 FastAPI app and request/response models
  ui/                  Streamlit chat + pages/evaluation.py
eval/                  splits, metrics, configs, runner, rescore, compare, report, insight judge; results/ (CSV)
scripts/               download_data, check_llm, chat (CLI), ask
tests/                 pytest, offline (fake LLM); one live test behind RUN_LIVE=1
data/                  databases, Chroma store, checkpoints, app.db (not committed)
docs/                  evaluation reports: error analysis, measurement, data-quirk notes
```
