# Self-Correcting Data Analyst Agent

Ask a question about a database in plain English. You get back the SQL, a
chart, and a short insight that only states what the data supports.

Under the hood, four agents work in a LangGraph workflow:

1. explore the schema
2. plan and write SQL
3. run it read-only, and diagnose and repair failures
4. report

A human approves expensive queries and answers clarifying questions.

Every claim about quality is measured by an eval harness on Spider: execution
accuracy against gold SQL, the same questions for each configuration, and the
results stored in SQLite.

> **Status (23 Dec 2026): complete.** The system is built, all four eval
> configurations have been run on the same 50 Spider questions, one follow-up
> change (data-quirk notes in the schema summary) was tested on a held-out
> 200-question split. A test run recorded on 23 Dec 2026 showed 134 offline
> tests passing and 1 live-LLM test skipped. The tests were not rerun while
> preparing this repository for publication.
> After any new eval or judge run, refresh the results table with
> `uv run python -m eval.readme_table`.

---

## Contents

- [Quick start](#quick-start-windows-powershell)
- [Architecture](#architecture)
- [The four agents](#the-four-agents)
- [Safety and error handling](#safety-and-error-handling)
- [Retrieval (RAG): where it is used, and why](#retrieval-rag-where-it-is-used-and-why)
- [Evaluation and results](#evaluation-and-results)
- [Design decisions and alternatives considered](#design-decisions-and-alternatives-considered)
- [Limitations](#limitations)
- [Project layout](#project-layout)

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

**LLM provider.** Groq (`openai/gpt-oss-120b`) is the default. OpenRouter and
Gemini can be chosen with `LLM_PROVIDER` in `.env`. See
[Design decisions](#design-decisions-and-alternatives-considered) for why the
default moved away from Gemini.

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

1. **Explore.** Build a compact `SchemaSummary` of the tables, columns, keys and
   three example values per column. On large schemas (10 or more tables), only
   the top-k tables relevant to the question are included, plus their
   foreign-key neighbours. In the app, this step also retrieves glossary
   definitions and similar solved examples (config 4).
2. **Write.** The LLM returns a `WriterOutput` containing a short `QueryPlan`
   and the SQL, grounded only in the summary.
   - If the question is ambiguous, it returns a clarifying question instead,
     and the graph pauses with `interrupt()`.
   - Follow-ups ("now by month") see the last 3 turns of the conversation:
     question, SQL and the first 10 result rows.
3. **Approve.** `EXPLAIN QUERY PLAN` plus row counts flag a query as expensive
   when either is true:
   - it does a full scan of a table with 100k or more rows;
   - it is a join with no `WHERE` filter, over tables with 100k or more rows in
     total, or over 5 or more tables of any size.

   An expensive query pauses the graph for the user's approval.
4. **Execute.** sqlglot validates the SQL (exactly one `SELECT`). It then runs
   on a read-only connection with a row cap and a timeout. The result is
   classified as one of these:
   - `ok`
   - `syntax_error`
   - `unknown_column_or_table`
   - `empty_result`
   - `implausible_result`
   - `timeout`
   - `unsafe`
   - `execution_error`
5. **Diagnose.** On failure, the Debugger returns a `Diagnosis` with a concrete
   fix instruction. The Writer tries again, with at most 3 retries. When the cap
   is reached, a failure report lists every attempt and its error.
6. **Report.** A rules-based chart choice, a Plotly figure, and an insight whose
   numbers are checked against the data. If the check fails, a template is used
   instead.

**State.** `AgentState` (Pydantic, `app/graph/state.py`) holds these fields:
`question`, `db_id`, `schema_summary`, `plan`, `sql_history` (every attempt with
its category, error and diagnosis), `result_preview`, `retry_count`,
`clarification_needed`, `approval_status`, `chart_spec`, `insight`, `errors`,
the conversation turns, and token usage.

**Routing** is three small pure functions in `app/graph/routing.py`, tested
without an LLM in `tests/test_routing.py`.

**Human-in-the-loop.** `interrupt()` saves the paused run in the SQLite
checkpointer. `POST /resume` with the thread ID continues it with
`Command(resume=answer)`. A refreshed browser finds the pending question again
through `GET /threads/{id}`.

---

## The four agents

| Agent | File | Uses the LLM? | Input → output |
|---|---|---|---|
| Schema Explorer | `app/agents/schema_explorer.py` | No | question, db → `SchemaSummary` (+ retrieved tables) |
| Query Planner/Writer | `app/agents/writer.py` | Yes | question, summary, history, attempts → `WriterOutput` (`QueryPlan` + SQL, or a clarifying question) |
| Executor/Debugger | `app/agents/executor_debugger.py` | Execution: no. Diagnosis: yes | SQL → result + category; failed attempt → `Diagnosis` |
| Insight Reporter | `app/agents/insight_reporter.py` + `app/tools/charts.py` | Insight text only | rows → `ChartSpec`, Plotly figure, insight |

Two agents work without the LLM where code is more reliable:

- **Schema Explorer:** schema inspection is deterministic, and deterministic
  code is cheaper and easier to test.
- **Chart choice:** a fixed rule produces the same chart every time.

The LLM is used where language is needed: writing SQL, explaining a failure,
and phrasing an insight.

---

## Safety and error handling

| Risk | Protection | Where | Test |
|---|---|---|---|
| Writes / DDL | DB opened with `?mode=ro` URI: SQLite itself refuses writes | `app/tools/db.py` | `test_phase0_db.py` |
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

All three retrieval parts share one persistent Chroma store (`data/chroma/`)
and the same local embedding model (all-MiniLM-L6-v2). The embeddings cost
nothing and need no API key.

| Component | What is embedded | How results are picked | Why it is worth it |
|---|---|---|---|
| Schema retrieval (`app/rag/schema_index.py`) | One document per table: name, columns, FK targets. Metadata `db_id` | Top-5 tables filtered by `db_id`, plus foreign-key neighbours; only for schemas with 10+ tables | Large schemas don't fit, or distract. Measured: 100% of gold tables retrieved on Spider dev (`eval/retrieval_eval.py`) |
| Few-shot examples (`app/rag/examples.py`) | Question text; SQL as metadata | Top-3. Curated examples for Chinook; Spider *train* examples (other databases) for Spider | Shows SQL patterns for the question's shape |
| Business glossary (`app/rag/glossary.py`) | Term + aliases (not the long definition); definition as metadata | Only entries with cosine distance ≤ 0.55, max 3 | Maps "revenue" or "active customer" to agreed column logic, so the Writer stops guessing or asking |

**Why Chroma and not FAISS.** Chroma has metadata filtering built in
(`where={"db_id": ...}`), so one collection serves every database. It also
persists to disk with no extra code, and it stores the documents and metadata
next to the vectors. FAISS is a faster vector index, but filtering, persistence
and document storage would be code we write ourselves. At a few thousand
vectors, speed doesn't matter.

**No leakage in the eval.**

- Spider train and dev use disjoint databases (140 vs 20). A test checks this.
- The 6 train questions whose text equals a dev question are never indexed.
- Eval questions are never added to the example pool.
- There is no Spider glossary, because writing one after reading the eval
  questions would leak answers. So on Spider, config 4 measures few-shot
  retrieval only.

**Hybrid BM25 + dense:** not used. It is only worth adding if an ablation shows
a gain, and dense retrieval already reaches 100% table recall on Spider dev.

---

## Evaluation and results

**Metric: execution accuracy.** Run the predicted SQL and the gold SQL on the
same database, then compare the result sets in `eval/metrics.py`:

- Rows are compared as a multiset, so duplicates count.
- Order matters only when the gold SQL has `ORDER BY`.
- Numbers are compared after rounding.
- **Strict** (the headline, stored with each result): columns must come in the
  gold's order.
- **Any column order**: Spider's official rule, re-scored from the stored SQL
  into a separate table by `eval/rescore.py`.
- **Excluding audited**: leaves out the 14 questions that
  `eval/data/gold_audit.json` flags as broken or ambiguous gold, explained
  in [docs/error_analysis.md](docs/error_analysis.md). It is a diagnostic,
  not the accuracy.

An LLM is never used to judge SQL correctness. Two runs are compared *paired*,
on the same questions, with McNemar's exact test (`eval/compare.py`). See
[docs/measurement.md](docs/measurement.md).

**Data:** 50 questions drawn once from Spider dev with a fixed seed and saved in
`eval/data/spider_dev_sample_50.json`, so every configuration answers the same
questions.

The question files in `eval/data/` contain questions and gold SQL from the
[Spider](https://yale-lily.github.io/spider) dataset (Yu et al., 2018), licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The error analysis read every failure in this set, so from now on it is only a
regression check. New changes are built on a fresh **tune** split (100
questions) and judged once on a **test** split (200). Both are drawn from the
other 984 dev questions, disjoint from each other and from the 50
(`--split tune|test`).

**The four configurations** (`eval/configs.py`):

1. `baseline`: raw DDL in the prompt, one LLM call, no repair.
2. `explorer`: the Schema Explorer summary (keys, example values, retrieval) instead of raw DDL.
3. `debugger`: the full LangGraph loop (plan → execute → diagnose → repair, max 3 retries).
4. `full`: config 3 plus few-shot and glossary retrieval.

Each run also stores average retries, failure categories, latency, tokens and
cost per question in `data/app.db`. The Streamlit **Evaluation** page and
`GET /eval/runs` show them.

<!-- results:start -->
| Config | Model | Question set | Questions | Execution accuracy (strict) | Any column order | Strict, excl. audited | First attempt | Avg retries | Latency (s) | Tokens / q | Run |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1. One-shot baseline | gpt-oss-120b | sample_50 | 50/50 | 72.0% | 74.0% | 91.7% (36 q) |  | 0.00 | 12.0 | 770 | `fb009f5d42d8` |
| 1. One-shot baseline | gpt-oss-120b | sample_50 | 50/50 | 74.0% | 74.0% | 94.4% (36 q) |  | 0.00 | 12.0 | 770 | `a862954300f3` |
| 2. + Schema Explorer | gpt-oss-120b | sample_50 | 50/50 | 72.0% | 72.0% | 94.4% (36 q) |  | 0.00 | 12.1 | 1034 | `1c1a2fcc0ed7` |
| 3. + Debugger loop | gpt-oss-120b | sample_50 | 50/50 | 66.0% | 66.0% | 88.9% (36 q) | 70.0% | 0.04 | 13.0 | 1330 | `e5e64f4749a6` |
| 4. + Few-shot and glossary | gpt-oss-120b | sample_50 | 50/50 | 64.0% | 64.0% | 88.9% (36 q) | 64.0% | 0.00 | 12.2 | 1445 | `a5db2940c579` |
| 1. One-shot baseline | gpt-oss-20b | sample_50 | 50/50 | 72.0% | 74.0% | 86.1% (36 q) |  | 0.00 | 12.0 | 826 | `b3461011b4c2` |
| 3. + Debugger loop | gpt-oss-20b | sample_50 | 50/50 | 68.0% | 70.0% | 88.9% (36 q) | 71.4% | 0.02 | 12.5 | 1275 | `eea94f90687d` |
| 2. + Schema Explorer | gpt-oss-120b | test | 200/200 | 74.0% | 76.0% |  |  | 0.00 | 12.0 | 1080 | `976f11f8986c` |
| 2. + Schema Explorer | gpt-oss-120b | test | 200/200 | 75.5% | 77.5% |  |  | 0.00 | 12.1 | 1074 | `4355f9fadb75` |
| 2b. + data-quirk notes (Rec. 2) | gpt-oss-120b | test | 200/200 | 72.5% | 75.0% |  |  | 0.00 | 12.3 | 1244 | `c453453d5c02` |
| 2b. + data-quirk notes (Rec. 2) | gpt-oss-120b | test | 200/200 | 72.5% | 75.0% |  |  | 0.00 | 14.5 | 1273 | `cb6a2867ba86` |
| 2. + Schema Explorer | gpt-oss-120b | tune | 100/100 | 74.0% | 80.0% |  |  | 0.00 | 12.0 | 1117 | `ef33276c49a3` |
| 2b. + data-quirk notes (Rec. 2) | gpt-oss-120b | tune | 100/100 | 72.0% | 78.0% |  |  | 0.00 | 12.2 | 1271 | `c40e0b795f0a` |

Insight quality (LLM judge `e89d12b18f3d`, 10 Chinook questions, 1-5 scale): faithful 4.7, relevant 4.7, clear 5.0; numbers check passed on 100.0%.
<!-- results:end -->

**What the numbers say:**

- **The agent stack did not beat the one-shot baseline on this sample.** That is
  a real result, not a bug to hide. Here is why:
  - **Spider-50 is easy for gpt-oss.** Both models made **zero** SQL errors in
    the baseline. Every failure was a *semantic* mismatch: a valid query that
    answers a slightly different question. A repair loop can only fix errors it
    can detect, so it fired on just 2 of 50 questions with 120b and 1 of 50 with
    20b.
  - **Some gold SQL is wrong.** On `flight_2`, the gold data has values with a
    leading space (`' APG'`). The Debugger "fixed" an empty result by trimming
    whitespace, which gives the answer a user wants but no longer matches the
    gold SQL. Final accuracy (66%) is below first-attempt accuracy (70%) for
    exactly this reason.
  - **50 questions is a small sample, and the runs are noisy.**
    - The 95% confidence interval on 72% is about ±12 points.
    - Running the unchanged baseline twice gave 72% and 74%.
    - Paired McNemar tests find no config different from another: baseline vs
      full is 5 against 1 discordant questions, p = 0.22, and 3 of those 5 are
      audited `flight_2` defects.
    - The fresh 200-question test split, and harder data such as BIRD, are the
      way to separate the configurations.
  - **Few-shot retrieval (config 4) didn't help either: 64% vs 66%.** Only 3
    of 50 answers changed: 1 gained and 2 lost, all semantic. In one, a
    shorter join skipped a table (`car_makers`); in another, "Kyle's friends"
    was read as two-way friendship where the gold SQL counts one direction.
    Spider train examples show SQL *patterns*, and this model already writes
    the patterns correctly; its misses are about meaning, which examples from
    other databases can't teach. It also costs about 9% more tokens per
    question (1,445 vs 1,330).
- **Data-quirk notes and join paths (Recommendation 2) didn't help on the
  pre-declared test**, so they stay off (`SCHEMA_PROFILE=false`). On the
  held-out 200 questions, each arm run twice: 74.0% / 75.5% for the plain
  summary vs 72.5% / 72.5% with the notes, McNemar p = 0.55 and 0.15. Every
  question the notes lose is on `flight_2`: the note says the airport codes
  carry a leading space, the model then writes `TRIM(...)` and gets the true
  answer (7 flights), while the gold SQL returns 0. Outside `flight_2` the
  notes are 1 to 2 points ahead, but that split was chosen after seeing the
  results and is not significant. Details: [docs/schema_profile.md](docs/schema_profile.md).
- **Where the agent parts do earn their place:**
  - Large schemas: retrieval finds 100% of gold tables while sending fewer tokens.
  - Unfamiliar schemas, where unknown-column errors are common.
  - Ambiguous questions: clarification.
  - Expensive queries: approval.
  - Business vocabulary: the glossary.

  Spider-50 measures none of these well.
- **Insight judge** (it reads only the insight, never the SQL): 4.7 faithful,
  4.7 relevant, 5.0 clear over 10 Chinook questions, and the number check
  passed on all 10. Reading the flagged answers individually matters more than
  the averages:
  - **A real miss:** one insight said "Jane Adams" for the employee Jane
    Peacock. The number check only checks numbers, so a wrong *name* gets
    through. A name check (every capitalised name must appear in the rows) is
    the obvious next guard.
  - **A judge error, fixed:** the first re-run (`dc85888ff954`) marked a
    correct minimum as unsupported, because the judge only saw the first 20
    rows. The judge is now told that the facts cover all rows.
  - **A matter of taste:** "revenue per year" summarised as total, average,
    best and worst year got relevance 2. The insight sits next to a chart of
    every year, so a summary is the intended behaviour, but a judge can
    disagree.
  - An earlier run (`f0f8ea159ea1`, before the grounding fixes) looked equally
    good on averages, yet reading the individual insights found an invented
    "million", sums of averages and statistics on ID columns. LLM-judge
    averages are a weak signal; read the issues.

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

- **The measurement is noisy, and the gold has defects.** An unchanged
  config moves 1 to 2 questions between runs, and 14 of the 50 gold answers are
  broken or ambiguous. The fresh splits are not audited, on purpose.
- **The eval is small and on an easy benchmark.** The four configurations
  are compared on 50 Spider dev questions, where differences of a few points
  are noise; only config 2 (with and without data-quirk notes) was run on the
  200-question test split. BIRD dev was verified as downloadable but not used.
- **Spider's gold SQL penalises correct handling of dirty data.** The
  data-quirk notes make the model trim padded codes on `flight_2`, which is
  right for a user and wrong for the benchmark, so execution accuracy can't
  show their benefit (docs/schema_profile.md).
- **Few-shot retrieval didn't raise Spider accuracy** (64% vs 66%, within
  noise). The glossary was not measured on Spider (no glossary exists there).
- **Insight grounding checks numbers and scale words, not names.** A swapped
  name ("Jane Adams" for Jane Peacock) passed the check and was caught only by
  the judge.
- **The free-tier LLM limit shapes the project.** Groq gives 200K tokens a day
  per model, which is roughly one 50-question run of a graph config. A paid key
  (about $0.0005 per question at the logged prices) removes this.
- **The glossary is hand-written for Chinook only.** "Active customer = an
  invoice in the last 12 months of the data" is a project assumption.
- **Expensive-query heuristics are SQLite-specific.** They also use simple
  thresholds (100k rows), and a real warehouse would need its own cost model.
- **The insight check catches invented numbers, not wrong reasoning.** For
  example, a correct number described with the wrong cause still passes, which
  is why the judge exists.
- **Single user, local only.** There is no authentication on the API, and the
  checkpointer is a local SQLite file.
- **The Debugger can "fix" a correct answer into a different one** when the gold
  data is odd (the `flight_2` whitespace case). It is told never to change
  filter values the user asked for, but it can still over-correct.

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
eval/                  dataset + splits, metrics, configs, runner, experiment (multi-day runs), rescore, compare, report, insight judge, readme_table
scripts/               download_data, check_llm, chat (CLI), ask
tests/                 pytest, offline (fake LLM); one live test behind RUN_LIVE=1
data/                  databases, Chroma store, checkpoints, app.db (not committed)
docs/                  evaluation reports: error analysis, measurement, data-quirk notes
```

Evaluation reports: the [error analysis](docs/error_analysis.md),
[the measurement method](docs/measurement.md) and
[the data-quirk notes experiment](docs/schema_profile.md).
