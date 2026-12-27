# Recommendation 1: a more reliable measurement

*8 Dec 2026. This step follows [the error analysis](error_analysis.md). It
changes only how results are measured and reported: no prompt, agent or model
changed, and no stored result was edited.*

## Goal

Make it possible to tell whether a change helps. The error analysis showed four
problems with the old setup:

- The metric was stricter than Spider's.
- 14 of the 50 gold answers were broken or ambiguous.
- The original 50-question sample has already been used for analysis.
- Run-to-run noise had never been measured.

## What was built

| File | What it does |
|---|---|
| `eval/metrics.py` | `results_match_any_column_order`: Spider's rule, where columns may come in any order. Rows still compare as multisets; order matters only with `ORDER BY`. The strict `results_match` is unchanged. |
| `eval/data/gold_audit.json` | Reviewed list of 14 questions in the 50-question sample: 9 `gold_defect` and 5 `ambiguous`, each with a one-line reason. |
| `eval/scores.py` | Four numbers per run: strict and any-column-order, each over all questions and excluding audited ones. |
| `eval/rescore.py` | Re-scores stored runs from their saved SQL (no LLM calls) into a new `eval_rescores` table. `eval_results` is never written. |
| `eval/dataset.py` | Fresh splits drawn from the 984 unused Spider dev questions: `tune` (100) and `test` (200), with seed 2026. They are disjoint from each other and from the 50. |
| `eval/run_eval.py` | `--split tune` / `--split test`. New runs record their question set and get the extra metric automatically. |
| `eval/compare.py` | Paired comparison of two runs: discordant questions and McNemar's exact p-value. |
| `eval/report.py`, `eval/readme_table.py`, Evaluation page | Show the question set and the extra scores next to the strict score. |
| `tests/test_measurement.py` | 10 tests: the metric, the audit file, disjoint splits, McNemar values, and that re-scoring leaves the stored score alone. |

The app database has one new table, `eval_rescores`, and one new column,
`eval_runs.question_set`. In the new column, NULL means "the original sample";
existing rows were not changed.

## Results

### Earlier runs, re-scored

| Run | Config | Strict (stored) | Any column order | Strict, excluding 14 audited (36 q) |
|---|---|---|---|---|
| `fb009f5d42d8` | 1 baseline, 120b | 72.0% | 74.0% | 91.7% |
| `1c1a2fcc0ed7` | 2 explorer, 120b | 72.0% | 72.0% | 94.4% |
| `e5e64f4749a6` | 3 debugger, 120b | 66.0% | 66.0% | 88.9% |
| `a5db2940c579` | 4 full, 120b | 64.0% | 64.0% | 88.9% |
| `b3461011b4c2` | 1 baseline, 20b | 72.0% | 74.0% | 86.1% |
| `eea94f90687d` | 3 debugger, 20b | 68.0% | 70.0% | 88.9% |

The any-column-order metric changed the result of exactly one question (q459), in three runs.

### Run-to-run noise

The same config was run twice: the baseline, 120b, on the same 50 questions. The
second run is `a862954300f3`, the only new LLM run.

- Strict: 72% → **74%**. One question flipped (q99).
- Any column order, excluding audited: 94.4% both times. Two questions flipped,
  in opposite directions (q99, q459).

So **one unchanged config moves by 1 to 2 questions between runs**, even at
temperature 0.

### Paired comparisons (McNemar exact, strict metric, 50 questions)

| A vs B | Only A right | Only B right | p |
|---|---|---|---|
| baseline vs explorer | 2 | 2 | 1.00 |
| baseline vs debugger | 5 | 2 | 0.45 |
| baseline vs full | 5 | 1 | 0.22 |
| debugger vs full | 2 | 1 | 1.00 |
| baseline vs **baseline (repeat)** | 0 | 1 | 1.00 |

With the any-column-order metric and the audited questions excluded, every p
value stays at 0.63 or above.

**Conclusion: none of the four configs is measurably different from another
on this set.** The 72% → 64% drop comes from a 5 to 1 split in discordant
questions, and 3 of those 5 are audited `flight_2` defects. This does not show
that the configs are equal either: 50 questions are too few to tell.

## How to read the numbers

- **The strict score over all questions is the primary reported metric.**
- **"Excluding audited" is optimistic.** The audit covered only questions that
  at least one run got wrong. A broken gold query that every run happened to
  match is not flagged, and dropping flagged questions mostly removes failures.
  Use this score to compare configs with each other, never as "the real
  accuracy".
- **The fresh splits are deliberately not audited.** Reading their failures to
  build an audit would make them "seen" too.

## Usage

Develop changes against the tune split only:

```powershell
uv run python -m eval.run_eval --config baseline --split tune
```

When a change is finished, run it once on the held-out split:

```powershell
uv run python -m eval.run_eval --config baseline --split test
```

Compare two runs on the same questions:

```powershell
uv run python -m eval.compare RUN_A RUN_B --metric any_column_order
```

After adding a metric, re-score the earlier runs:

```powershell
uv run python -m eval.rescore
```

**Rules:**

1. Read failures only on `tune`. Run `test` once per finished change, and decide
   whether to keep the change before reading its failures.
2. Use the original 50 only as a regression check.
3. Proposed evaluation rule: count a change as a gain only if it beats the old
   config on `test` with a small p value (< 0.05), *and* by more than the
   run-to-run noise.
4. Do not put database, table or column names from Spider dev in prompts or
   code. The splits share databases with the 50, so such a hint would leak.

**Cost.** A 200-question `test` run is about 150K tokens for the baseline and
about 270K for the graph configs. Groq's free tier allows 200K per model per
day, so a graph run on `test` needs two days or a paid key. On a paid key it
costs about $0.12 per run at the logged prices.
