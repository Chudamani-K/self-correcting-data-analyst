# Recommendation 2: data quirks and join paths in the schema summary

Status: **final** (2026-12-23). All six runs are complete: two on the tune split, four on the 200-question
test split.

## What changed

`app/tools/column_profile.py` adds two generic, automatic things to the Schema Explorer's summary (no hand-written
hints for any database):

* **Column notes** (facts, not instructions): values with leading/trailing spaces, numbers stored as text (with the
  non-numeric values listed), and placeholder strings such as `'null'` or `''`.
* **Join paths**: the shortest foreign-key path (2-3 hops) between shown tables that have no direct FK.

Config `explorer_profiled` is config `explorer` plus this text. Same model (Groq `openai/gpt-oss-120b`), same
prompts, same settings, so a paired comparison isolates the effect of the profile. The app default stays
`SCHEMA_PROFILE=false` (see "Decision").

## Method

* Tuned on nothing: the feature was designed from the error analysis, and the tune split was only run to check it.
* Held-out **test split** (200 Spider dev questions, seed 2026, disjoint from the 50 sample questions and the tune
  split), each arm run **twice**, in interleaved order (old, new, old, new) over several days of free quota.
* Paired comparison with an exact McNemar test (`eval/compare.py`). The gold audit file covers only the 50 sample
  questions, so "excluding audited" equals the full score on this split.

| Run | Split | Config | Run id |
|---|---|---|---|
| tune, old | tune 100 | explorer | ef33276c49a3 |
| tune, new | tune 100 | explorer_profiled | c40e0b795f0a |
| test run 1, old | test 200 | explorer | 976f11f8986c |
| test run 1, new | test 200 | explorer_profiled | c453453d5c02 |
| test run 2, old | test 200 | explorer | 4355f9fadb75 |
| test run 2, new | test 200 | explorer_profiled | cb6a2867ba86 |

## Results (the planned test evaluation)

| Comparison | Strict | Any column order | Discordant (old only / new only) | McNemar p (strict) |
|---|---|---|---|---|
| Tune: old vs new (100 q) | 74.0% vs 72.0% | 80.0% vs 78.0% | 5 / 3 | 0.73 |
| Test run 1: old vs new (200 q) | 74.0% vs 72.5% | 76.0% vs 75.0% | 7 / 4 | 0.55 |
| Test run 2: old vs new (200 q) | 75.5% vs 72.5% | 77.5% vs 75.0% | 9 / 3 | 0.15 |
| Noise: old vs old (200 q) | 74.0% vs 75.5% | 76.0% vs 77.5% | 2 / 5 | 0.45 |
| Noise: new vs new (200 q) | 72.5% vs 72.5% | 75.0% vs 75.0% | 2 / 2 | 1.00 |

**Verdict on the pre-declared metric: no improvement.** The new summary scores 1.5-3 points lower in every pairing,
none of it statistically significant. The two copies of the same config differ by up to 1.5 points, so the
difference is close to run-to-run noise.

## Why the score is lower: flight_2 (additional analysis after the test)

The questions the old summary gets right and the new one gets wrong are the same in every pairing: q206, q215,
q217, q218, q253, q257 (and q222 in run 1). All are on `flight_2`, the database whose airport codes are stored with
a leading space (`' ATO'`). The new note says so, and the model then writes `TRIM(DestAirport) = 'ATO'`. Spider's
gold SQL compares without TRIM and so returns the wrong answer:

```
SELECT count(*) FROM flights WHERE DestAirport = 'ATO'        -- gold: 0
SELECT count(*) FROM flights WHERE TRIM(DestAirport) = 'ATO'  -- new summary: 7 (the true count)
```

On flight_2, the feature identifies and handles the leading-space issue. The benchmark marks the corrected SQL as
incorrect. Splitting the score:

| Run | flight_2 (15 q) | All other questions (185 q) |
|---|---|---|
| old, run 1 | 11 / 15 | 74.1% |
| new, run 1 | 4 / 15 | 76.2% |
| old, run 2 | 12 / 15 | 75.1% |
| new, run 2 | 4 / 15 | 76.2% |

Without flight_2 the new summary is ahead in both pairs (run 1: 0 old-only vs 4 new-only, p = 0.125; run 2: 1 vs 3,
p = 0.63). This is exploratory analysis because the questions were selected after observing the results. Neither
p-value is below 0.05. The new-only wins elsewhere are a mix: q147 (car_1) uses the printed join path, while q535,
q897 and q981 also flip between two runs of the *old* config, so they look like noise.

## Decision

* Keep `SCHEMA_PROFILE=false` as the default. The planned test evaluation shows no measurable improvement.
* Summary: "The profile helps the model handle padded airport codes by trimming whitespace. However, Spider's gold
  SQL does not account for this data issue, so the corrected query receives a lower execution-accuracy score. On the
  remaining databases, the results are slightly better, but the difference is not statistically significant."
* A real test of the feature needs a benchmark whose gold SQL handles dirty data (for example BIRD dev), or a fixed
  gold file for flight_2. Both are larger pieces of work and are not started.

## Reproduce

```powershell
uv run python -m eval.experiment rec2 --status
uv run python -m eval.compare 976f11f8986c c453453d5c02 --metric strict
uv run python -m eval.compare 4355f9fadb75 cb6a2867ba86 --metric any_column_order
```
