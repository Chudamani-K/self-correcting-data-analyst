# Error analysis of the 50-question Spider eval

*8 Dec 2026. This is a read-only analysis: no code, prompts or stored results
were changed. All recommendations are hypotheses that still need a test on new
questions.*

**Runs analysed.** These are the four configurations on `gpt-oss-120b`, all
over the same 50 questions:

| Config | Run | Accuracy |
|---|---|---|
| 1 baseline | `fb009f5d42d8` | 72% |
| 2 explorer | `1c1a2fcc0ed7` | 72% |
| 3 debugger | `e5e64f4749a6` | 66% |
| 4 full | `a5db2940c579` | 64% |

The two `gpt-oss-20b` runs (`b3461011b4c2`, `eea94f90687d`) are used as a
second opinion.

**Method.**

1. Every failed prediction was examined: 63 across the four 120b runs, covering 20
   distinct questions.
2. Each gold SQL and each predicted SQL was re-executed read-only on the Spider
   databases, and the actual rows were compared.
3. Where the gold SQL looked suspicious, the underlying data was checked directly,
   for example column types, whitespace and ties.
4. The metric was re-run offline with three looser comparisons: column order
   ignored, rows compared as sets, and extra columns dropped. These are
   diagnostics only. The official scores stay as stored.

---

## Summary

1. **Most failures are not model mistakes.** Each config has only **2 to 5
   genuine errors out of 50**. The rest of its 14 to 18 failures are:
   - gold SQL that depends on a data defect or is plainly wrong (4 to 7 per config);
   - questions with two defensible readings (4 to 5 per config);
   - our metric being stricter than the official Spider one (1 to 3 per config).
2. **Config 3 and 4 lost accuracy mostly on broken gold, not on reasoning.**
   - 3 of config 3's 5 new failures are `flight_2` questions. There, the airport
     codes in `flights` have a leading space (`' APG'`), so the gold SQL quietly
     returns 0 or no rows.
   - Our pipeline shows the model those spaces (example values plus the rule
     "match literal values exactly"). The model then writes queries that find the
     real flights, which no longer match the gold.
3. **Among the genuine errors, schema linking on a badly named schema dominates.**
   - 4 of the 6 questions with genuine errors are on `car_1`, where
     `car_names.Model` holds brands and `car_names.Make` holds model names.
   - The errors are wrong join paths, the wrong table for "models", and a text
     column holding `'null'` strings.
4. **The repair loop never fixed a scored answer.** It fired twice in config 3,
   and both times it turned a first attempt that matched the gold into a
   mismatch, because both golds were the broken `flight_2` empty results.
5. **The 50-question set cannot separate the configs.** Configs 3 and 4 differ
   by 3 questions in total (1 gained, 2 lost). With 50 questions the 95%
   interval is about ±12 points. We have also never re-run the same config, so
   the run-to-run noise is unknown.

---

## 1. Failures by root cause

Each question gets one root cause. The verdict says whose fault it is:

- **Genuine:** the prediction answers the question wrongly.
- **Gold:** the gold SQL is wrong or depends on a data defect.
- **Ambiguous:** both readings are defensible.
- **Metric:** the prediction is right, but our comparison is stricter than needed.

| Q | Database | Root cause | Verdict | Failed in |
|---|---|---|---|---|
| q6 | concert_singer | Schema understanding: picked `Name` (singer) instead of `Song_Name` | Genuine | 3, 4 |
| q94 | car_1 | Schema understanding + joins: counted `car_names` rows instead of `model_list` | Genuine | 3, 4 |
| q95 | car_1 | Filtering / data types: `CAST('null' AS INTEGER) = 0` picked the missing rows as "minimum" | Genuine **and** gold wrong | 1, 2, 3, 4 |
| q99 | car_1 | Joins: wrong join path between `car_names` and `car_makers` | Genuine | 1, 4 |
| q178 | car_1 | Joins: `car_makers.Id = car_names.MakeId` (MakeId is a car id) | Genuine | 2 |
| q459 | wta_1 | Aggregation: `SUM(tours)` over ranking snapshots; plus gold column order | Genuine (2, 3, 4) / Metric (1) | 1, 2, 3, 4 |
| q159 | car_1 | Gold SQL reasoning: `ORDER BY Horsepower` on a TEXT column picks `'null'` | Gold | all |
| q203 | flight_2 | Filtering / data quality: codes stored as `' APG'` | Gold (data defect) | 2, 3, 4 |
| q223 | flight_2 | Joins / data quality: gold join matches nothing | Gold (data defect) | 3, 4 |
| q225 | flight_2 | Joins / data quality: gold returns no rows | Gold (data defect) | all |
| q228 | flight_2 | Joins / data quality: gold returns no rows | Gold (data defect) | all |
| q238 | flight_2 | Filtering / data quality: gold returns no rows | Gold (data defect) | 3, 4 |
| q563 | student_transcripts_tracking | Aggregation: gold averages a text date and gets `1989.93` | Gold | all |
| q367 | cre_Doc_Template_Mgt | Ambiguity: "all document ids" includes documents with 0 paragraphs (LEFT JOIN) | Ambiguous | all |
| q574 | student_transcripts_tracking | Ambiguity + ties: zero-result transcripts; a 6-way tie under `LIMIT 1` | Ambiguous / gold ill-defined | all |
| q777 | world_1 | Nested queries / ambiguity: "larger than any" read as MAX; gold uses MIN | Ambiguous | all |
| q890 | network_1 | Joins / ambiguity: friendship one-way (gold) vs both ways | Ambiguous | 1, 2, 4 |
| q980 | dog_kennels | Filtering / ambiguity: "temporarily" read as "no dog currently in" | Ambiguous (model over-reads) | all |
| q65 | pets_1 | Other: gold repeats a student with 2 dogs; the prediction lists them once | Metric (duplicates) | all |
| q867 | network_1 | Other / output shape: added `name` next to `grade` | Metric (extra column) | 1, 3 |

**Totals over the 20 questions:**

| Category | Questions |
|---|---|
| Data quality / gold defect | 8 |
| Ambiguity | 5 |
| Joins / schema understanding | 4 |
| Aggregation (genuine) | 1 |
| Data types / filtering (genuine) | 1 |
| Output shape / metric | 3 |

q95 and q459 appear in two rows of the table above, because each has both a
genuine error and a gold or metric problem.

There were **no** syntax errors, unknown columns or timeouts in any 120b run.
Every failure is a valid query that returns different rows.

### Evidence: genuine model failures

**q99, joins.** *"Find the name of the makers that produced some cars in the year of 1970?"*
- Gold: `cars_data → car_names (MakeId) → model_list (Model) → car_makers (Maker = Id)`, which gives 11 makers.
- Config 4: `JOIN car_makers cm ON cn.MakeId = cm.Id`. It skips `model_list` and joins a car id to a maker id. That returns 22 rows, i.e. every maker.
- Config 1: `cn.Make = cm.Maker`. It compares a full model name (`'chevrolet chevelle malibu'`) to a brand (`'chevrolet'`), so it returns 0 rows.
- Configs 2 and 3 got it right with the full 4-table path.

**q94, schema understanding.** *"…how many models it produces?"*
- Gold counts `model_list` rows per maker: General Motors has 5.
- Config 4 joined `model_list → car_names` and counted car variants: General Motors gets 93.
- Config 3 joined `car_names.MakeId = car_makers.Id`, which counts 1 for everyone.
- The misleading column name `car_names.Model` pulls the model toward the wrong table.

**q95, data types / NULL sentinel.** *"Which model of the car has the minimum horsepower?"*
- `Horsepower` is TEXT, and 6 rows contain the string `'null'`.
- Every config cast `Horsepower` to a number, which turns `'null'` into 0. So all of them returned cars with **no** horsepower recorded (`ford`).
- The real minimum is 46 (volkswagen).
- The gold is also wrong: it sorts the text and gets `'100'` (amc). No correct answer can match it.

**q6, column selection.** *"Show the name and the release year of the song by the youngest singer."*
- Configs 3 and 4 returned `Name` (the singer's name) instead of `Song_Name`.
- Configs 1 and 2 got it right. gpt-oss-20b's one-shot baseline made the same mistake, so the graph's Writer prompt is not the only factor.

**q459, aggregation.** *"…the player who did the most number of tours."*
- Configs 2, 3 and 4 used `SUM(tours)` across a player's ranking rows. `rankings` has one row per player per ranking date, so summing a per-date value over many dates is a different measure from the gold's single largest value. They returned Eleni (GRE); the gold answer is Julia (USA).
- Config 1 used `MAX(tours)` and found Julia, but still failed on a metric detail, explained in the next section.

### Evidence: gold or data problems

**flight_2 (q203, q223, q225, q228, q238).**
- Every airport code in `flights` starts with a space (`'[ APG]'`). The codes in `airports` don't (`'[AAF]'`).
- So the gold's `SourceAirport = "APG"` counts **0** flights (the real answer is 11). The gold's joins between `airports` and `flights` return **no rows** at all.
- A prediction can only match by being equally broken. That's why config 1 "wins" q203, q223 and q238.
- 7 of the 50 questions (14%) are on `flight_2`.

**q159.** `ORDER BY Horsepower DESC` on TEXT puts `'null'` first. The gold therefore compares against a car with unknown horsepower and gets 39. All predictions use the true maximum (230) and get 399.

**q563.** `avg(transcript_date)` on text dates returns `1989.93`, which is not a date. Every prediction computes the real average date (`1990-06-11`).

### Evidence: ambiguous questions

- **q777, "larger than that of any country in Africa".**
  - The gold reads it as "larger than at least one" (MIN) and gets 51 countries.
  - Every config and both models read it as "larger than all" (MAX) and get 6.
  - Most English readers would side with the models.
- **q890, Kyle's friends.**
  - `Friend` stores pairs in one direction: (1501→1934), (1316→1934), (1934→1304).
  - The gold follows one direction and gets 1 friend. Treating friendship as mutual gives 3.
- **q367, "Show all document ids".** The gold lists only the 10 documents that have paragraphs. The predictions list all 15, with 0 for the empty ones.
- **q574, the transcript with the least results.**
  - 4 transcripts have 0 results. The gold's inner join ignores them.
  - Among the rest, 6 transcripts tie at 1 result, so the gold's `LIMIT 1` picks one arbitrarily.
- **q980, "temporarily do not have any dogs".**
  - The gold counts owners with no dogs at all (3).
  - The 120b model reads "temporarily" as "no dog currently in the kennel" (15).
  - gpt-oss-20b's baseline answered 3. This is closer to a model over-reading than to true ambiguity.

### Evidence: metric strictness

- **q459, column order.** The question asks for "first name and country code", but the gold returns `country_code, first_name`. Our metric compares rows as ordered tuples, so config 1's correct `('Julia','USA')` fails. The official Spider test-suite evaluator treats results that differ only in column order as equal.
- **q867, extra column.** Configs 1 and 3 returned `name, grade`. Dropping the extra column would match the gold exactly.
- **q65, duplicates.** The gold returns Tracy twice, because Tracy has two dogs. The prediction lists each student once. Spider's evaluator also compares multisets, so this one fails under both metrics.

---

## 2. Genuine failures vs. questionable gold

| Config | Failures | Genuine | Gold / data defect | Ambiguous | Metric |
|---|---|---|---|---|---|
| 1 baseline | 14 | 2 (q95, q99) | 4 | 5 | 3 |
| 2 explorer | 14 | 3 (q95, q178, q459) | 5 | 5 | 1 |
| 3 debugger | 17 | 4 (q6, q94, q95, q459) | 7 | 4 | 2 |
| 4 full | 18 | 5 (q6, q94, q95, q99, q459) | 7 | 5 | 1 |

**How to read this honestly:**

- "Ambiguous" is not "free points". A product should pick the reading users
  expect. These rows say the question can't tell the configs apart, not that
  the model was right.
- Under the official column-order rule, config 1 would score 74% (q459; one question is 2 points). No
  other stored score changes.
- I am **not** proposing a new headline number. Scores stay as stored. Section 7
  describes how to report an audited score next to the strict one.

---

## 3. What each config added or fixed

Each line lists the questions that changed, compared with the config before it.

**Config 1 → 2 (Schema Explorer summary instead of raw DDL): net 0.**
- **Fixed:**
  - q99: a genuine join error.
  - q867: the extra column disappeared.
- **Broke:**
  - q178: a genuine join error.
  - q203: the model saw `' APG'` among the example values and used `TRIM`, so it found the real flights but no longer matched the broken gold.

**Config 2 → 3 (graph Writer with a plan, then the repair loop): net −3.**
- **Fixed:**
  - q178.
  - q890: it read friendship one-way, like the gold.
- **Broke:**
  - q223 and q238: **the repair loop itself.** The first attempt matched the gold (both empty). The Debugger treated the empty result as a failure and "fixed" it with `TRIM`, or with the literal `' APG'`.
  - q6 and q94: genuine new errors.
  - q867: the extra column came back.

**Config 3 → 4 (adds few-shot examples): net −1.**
- **Fixed:** q867.
- **Broke:**
  - q99: a genuine join error.
  - q890: friendship read both ways.

**Overall, config 1 → 4: +1, −5.** The five lost questions are:
- q6 and q94: genuine errors;
- q203, q223 and q238: `flight_2` data defects.

**Instability.** Across the 4 configs, 5 questions flip between right and
wrong (q6, q94, q99, q178, q890). The SQL changes from config to config, even
at temperature 0, because the prompt changes. We have never run the *same*
config twice, so we can't separate "the config helped" from "the model varied".

---

## 4. The biggest bottleneck

**First, the measurement.** About two-thirds of each config's failures come from:
- gold SQL that depends on a data defect;
- questions with two readings;
- a metric that is stricter than Spider's.

On top of that, 50 questions give ±12 points of uncertainty, and no repeat runs
exist. Until that's fixed, no change to the agent can be shown to help, and
some changes look harmful only because they make the model *more* correct about
the data (the `flight_2` cases).

**Second, among real errors: schema linking on misleading schemas.**
- 4 of the 6 genuine-error questions are on `car_1`:
  - join paths through a misnamed column;
  - the wrong table for "models";
  - text columns holding numbers and `'null'` strings.
- The model knows SQL well: zero syntax errors, and correct nested queries and
  set operations everywhere else. What it misreads is *what the columns mean*.

---

## 5. Are the prompts, schema context, few-shot and retrieval helping?

| Component | Evidence | Verdict |
|---|---|---|
| **Schema summary** (keys + 3 example values) | Fixed q99 (correct join path). Showing `' APG'` led to `TRIM` on q203 (right for users, wrong for the gold). Its 3 example values for `Horsepower` (`'130','165','150'`) don't show the 6 `'null'` strings, so q95 stays wrong. | Helps understanding, but hides data quirks that sit outside the first 3 values |
| **Schema retrieval** | Only active for schemas with 10 or more tables. In this sample, only `student_transcripts_tracking` (11 tables, 4 questions) qualifies, and its 2 failures are gold or ambiguity problems. | **Not actually tested** by this eval. Config 2 measured the summary format, not retrieval |
| **Graph Writer prompt** (plan first; "match literal values exactly (case, spaces, spelling)"; "columns in the order asked") | The literal-value rule explains q238 in config 3, which used `' APG'` verbatim. New errors q6 and q94 appeared with this prompt, but one run per config can't prove the cause. The column-order rule is correct, and it is the gold of q459 that breaks it. | Mixed. The literal-value rule is right for real data but interacts badly with defective gold |
| **Repair loop** (Debugger) | Fired 2 times in config 3, and both turned a gold-matching answer into a mismatch. 0 scored fixes. No syntax or unknown-column errors happened, so there was nothing it is built to fix. | Untested on the errors it targets. On this set it only reacts to empty results, which are often the broken gold here |
| **Few-shot** (Spider train) | Examples are matched on the *topic* of the question, not the *shape* of its SQL. For q99, a 4-table join question, the 3 examples were single-table `manufacturer` queries; config 4 then dropped `model_list` from the join. For q459, a `GROUP BY … count` awards example came with the `SUM(tours)` error. Tokens per question +9%. | No evidence it helps, with weak signs it nudges toward simpler or wrong shapes. Correlation only |
| **Glossary** | Inactive on Spider. | Not measured |

---

## 6. Three highest-impact improvements (hypotheses)

The ranking weighs expected benefit against effort. None of these adds an
agent, and none is proven yet.

### 1. Make the measurement trustworthy

**Benefit:** highest. **Complexity:** low.

What to do:
- **Add a column-order-insensitive comparison**, as the official Spider
  evaluator does. Report it next to the strict score; don't replace it.
- **Keep a reviewed gold-audit file** (`eval/data/gold_audit.json`). It lists
  question ids with a known gold or data defect and a one-line reason, like the
  table in section 1. Report "strict" and "excluding audited" side by side.
  Never edit the gold SQL or the stored results.
- **Use a bigger, fresh test set and repeat runs**, as described in section 7.

Why first: without it, recommendations 2 and 3 can't be judged. The current
set has 7 `flight_2` questions whose gold rewards ignoring the data.

About a day of work: two small functions, a JSON file and their tests.

### 2. Put the data quirks and join paths into the schema summary

**Benefit:** medium. **Complexity:** low to medium.

What to do, all deterministic code in the Schema Explorer with no new LLM calls:
- For TEXT columns that mostly hold numbers, report the non-numeric values
  (for example, `Horsepower: TEXT, numeric except 6 × 'null'`).
- Report values with leading or trailing spaces.
- List the FK join paths between tables explicitly, for example
  `car_names.Model → model_list.Model → model_list.Maker → car_makers.Id`.

It targets q95, q94, q99 and q178: 4 of the 6 genuine-error questions.

Risk: the hints must stay generic, with no `car_1`-specific rules. Section 7
explains how to check that.

### 3. Self-consistency vote

**Benefit:** medium. **Complexity:** medium. **Cost:** about 3× the tokens.

What to do:
- The Writer produces 3 candidate queries, at a temperature slightly above 0.
- The Executor runs all three and keeps the answer that most candidates agree
  on (the same result rows). With no majority, it keeps the first.
- It fits inside the existing Writer and Executor, with no new agent.

The evidence for trying it: on 5 questions, different configs got different
answers and at least one was right. That is the variance a vote is meant to
average out.

Blocker: tripling the tokens exceeds Groq's free 200K tokens/day for any
meaningful test set. It needs a paid key (about $0.002 per question) or several
days per run.

**Deliberately not recommended:**
- **More agents.** No failure is caused by a missing role.
- **Hybrid BM25.** Retrieval isn't the bottleneck, and it is barely exercised here.
- **More few-shot examples.** There's no evidence they help.
- **Prompt rules aimed at specific questions** ("larger than any means MIN"):
  that would be tuning to this set.

---

## 7. Testing improvements without leaking the 50 questions

1. **Treat the 50 as seen.** This analysis read every failure, so any fix
   inspired by them is contaminated for that set. Keep them as a **frozen
   regression set**: run them only to check that nothing broke, and never claim
   a gain from them.
2. **Draw two new splits from the other 984 Spider dev questions**, with fixed
   seeds, disjoint from each other and from the 50:
   - **dev-tune** (100 questions): the only set whose failures you read while
     building a change.
   - **held-out test** (200 questions): run once per *finished* change, and
     never read its individual failures before deciding.
3. **Keep changes generic.**
   - Spider dev has only 20 databases, so the new splits share databases
     (`car_1`, `flight_2`…) with the 50.
   - A database-specific hint, such as "in car_1, Model means brand", would
     leak. Rule: no `db_id`, table or column names from Spider dev in prompts or
     code.
   - A simple pytest can grep the prompt files for the dev database names.
4. **Measure noise before claiming a gain.**
   - Run the unchanged config twice on held-out test to see the run-to-run
     variation.
   - Compare configs **paired** on the same questions. Count the questions one
     config gets right and the other wrong, and apply McNemar's test to those
     counts. A change counts only if it wins clearly beyond that noise.
5. **Confirm on BIRD dev**, a second benchmark that has never been used.
   Verified as downloadable; its larger, messier schemas are also
   where schema retrieval and the repair loop should finally get exercised.
6. **Budget.** A 200-question graph run is about 270K tokens, which is more than
   one day of Groq's free tier for one model. Either run it over two days, or
   use a paid key: about $0.12 per run at the logged prices, or about $0.35 with
   the self-consistency vote.

---

## Appendix: how this was produced

- **Data:** `data/app.db`, tables `eval_results` and `eval_runs`. Read with
  SELECT only.
- **Re-execution:** every gold and failed predicted query was run through the
  project's read-only connection (`connect_readonly`, `mode=ro`).
- **Looser comparisons:** computed in a scratch script; nothing was written back.
- **Few-shot retrieval** for q94, q99, q459, q867 and q890 was re-queried from
  the existing Chroma index (no LLM calls).
- **Not checked:** the content of the Writer's plans, which the eval doesn't
  store, and whether repeated runs of one config agree. Both are listed as gaps
  above.

**Source on the Spider evaluator** (column order ignored, multiset rows,
ordered only with ORDER BY): Zhong et al., *Semantic Evaluation for Text-to-SQL
with Distilled Test Suites*, <https://arxiv.org/pdf/2010.02840>. The exact
current code in `taoyds/test-suite-sql-eval` was not checked.
