"""Agent 4: Insight Reporter. It turns a query result into a chart and a short insight.

Steps:
  1. Chart: `choose_chart()` from the result's shape (rules, no LLM).
  2. Facts: compute simple statistics IN PYTHON (row count, total, min, max,
     each row's share of the total). LLMs are bad at arithmetic; Python isn't.
  3. Insight: the LLM writes 2-3 sentences using ONLY the rows and those facts.
  4. Grounding check: every number in the insight must appear in the rows,
     the facts or the question. If not, ask once for a rewrite; if it still
     fails, fall back to a plain template sentence.

Step 4 is what makes "only states what the data supports" enforceable. It
catches invented numbers and miscalculated percentages. It can't catch every
wrong claim (e.g. "sales are growing" from 2 points), which is why the prompt
also forbids causes and trends the data doesn't show, and why the eval has an
LLM judge for insight quality (eval/insight_judge.py).
"""

import logging
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel

from app.llm import invoke_text
from app.schemas import TokenUsage
from app.tools.charts import MAX_CHART_COLUMNS, ChartSpec, choose_chart, is_identifier
from app.tools.db import QueryResult

logger = logging.getLogger(__name__)

PREVIEW_ROWS = 20  # rows shown to the LLM; facts are computed over ALL rows

REPORTER_PROMPT = """You write a short insight (2-3 sentences) about a query result for a business user.
Rules:
- Use ONLY the rows and the precomputed facts below. Copy numbers exactly as given
  (you may round to fewer decimals). Never compute new numbers yourself.
- Never add units or scales the data doesn't state (no "million", no currency unless
  the question or a column name says it is money).
- State what the data shows: largest/smallest, totals, shares, clear differences.
- Never claim causes, forecasts or trends the data does not show.
- Totals and shares cover only the rows returned (e.g. the top 3), not the whole database:
  say "of these three customers' total", never "the full total" or "all customers".
- Only if the facts say "(truncated)", mention that the numbers cover only the rows returned.
- Plain English, no SQL, no column-name jargon where a normal word works.
- The reader also sees a chart of all rows: highlight what matters, don't list every value.
Reply with the insight text only: no heading, no bullet points, no markdown."""


class ReportResult(BaseModel):
    chart_spec: ChartSpec
    insight: str
    grounded: bool        # False if we fell back to the template
    usage: TokenUsage = TokenUsage()


# ---------------------------------------------------------------------------- facts

def _fmt(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".")


# Columns whose values must not be added up: a "total of averages" is meaningless.
_NOT_ADDITIVE = re.compile(r"avg|average|mean|rate|ratio|pct|percent|share|median|price", re.IGNORECASE)


def compute_facts(result: QueryResult, spec: ChartSpec) -> list[str]:
    """Simple, correct statistics the LLM may quote."""
    facts = [f"rows returned: {len(result.rows)}" + (" (truncated)" if result.truncated else "")]
    for index, column in enumerate(result.columns):
        values = [row[index] for row in result.rows
                  if isinstance(row[index], (int, float)) and not isinstance(row[index], bool)]
        if len(values) < 2 or len(values) != len(result.rows) or is_identifier(column):
            continue
        total = sum(values)
        additive = not _NOT_ADDITIVE.search(column)
        scope = f"over these {len(values)} rows"
        facts.append(f"{column} {scope}: " + (f"total {_fmt(total)}, average {_fmt(total / len(values))}, "
                                              if additive else "") +
                     f"min {_fmt(min(values))}, max {_fmt(max(values))}")
        # Share of total per label, only for the charted measure with a label column.
        if spec.chart_type == "bar" and column == spec.y and total > 0 and additive:
            labels = [str(row[result.columns.index(spec.x)]) for row in result.rows]
            top = sorted(zip(labels, values), key=lambda p: p[1], reverse=True)[:10]
            facts.append(f"share of the {column} total {scope}: " +
                         ", ".join(f"{label} {100 * v / total:.1f}%" for label, v in top))
        # One line per series (e.g. per customer), so the insight can compare them.
        if spec.series and column == spec.y and additive:
            groups = [str(row[result.columns.index(spec.series)]) for row in result.rows]
            per_group: dict[str, float] = {}
            for group, value in zip(groups, values):
                per_group[group] = per_group.get(group, 0) + value
            facts.append(f"{column} total per {spec.series}: " +
                         ", ".join(f"{g} {_fmt(v)}" for g, v in per_group.items()))
    return facts


# ---------------------------------------------------------------------------- grounding

_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def _numbers_in(text: str) -> list[float]:
    found = []
    for match in _NUMBER.findall(text):
        try:
            found.append(float(match.replace(",", "").rstrip(".")))
        except ValueError:
            pass
    return found


def unsupported_numbers(insight: str, allowed_text: str) -> list[float]:
    """Numbers in the insight that don't match any number in the evidence.

    'Match' allows rounding: 33.3 matches 33.33333, 1.2 (million) is NOT
    handled, so the prompt asks to copy numbers as given. Small whole numbers
    (<= 10) are skipped: they're usually counts like "top 3", not data claims.
    """
    # 100 is always allowed: "100%" / "all of the total" is definitional, not a data claim.
    allowed = [*_numbers_in(allowed_text), 100.0]
    return [number for number in _numbers_in(insight)
            if not (number.is_integer() and abs(number) <= 10)
            and not any(_close_enough(number, a) for a in allowed)]


def _close_enough(claimed: float, actual: float) -> bool:
    """True if `claimed` is `actual`, possibly rounded (to 1-2 decimals, to a
    whole number, or within 0.1% for big numbers)."""
    if round(actual) == claimed:
        return True
    if abs(actual) >= 1:
        return abs(claimed - actual) <= max(0.051, abs(actual) * 0.001)
    return abs(claimed - actual) <= 0.0051


# Scale/unit words change a number's meaning ("2,328.6" vs "2,328.6 million")
# without changing its digits, so the number check alone can't catch them.
_SCALE_WORDS = re.compile(r"\b(thousand|million|billion|trillion|bn|mn)\b", re.IGNORECASE)


def unsupported_scale_words(insight: str, allowed_text: str) -> list[str]:
    """Words like 'million' in the insight that the data/question never used."""
    allowed = {w.lower() for w in _SCALE_WORDS.findall(allowed_text)}
    return sorted({w.lower() for w in _SCALE_WORDS.findall(insight)} - allowed)


def is_raw_listing(result: QueryResult) -> bool:
    """Too many columns to summarise: e.g. SELECT * over a join of many tables."""
    return len(result.columns) > MAX_CHART_COLUMNS


def raw_listing_insight(result: QueryResult) -> str:
    """No LLM for raw listings: statistics over unrelated columns of a truncated
    join ("track lengths average 268,477 ms") are true but meaningless."""
    size = f"{len(result.rows):,} rows" + (" (cut off at the row limit)" if result.truncated else "")
    return (f"This is a raw listing of {size} and {len(result.columns)} columns, not a summary, so there is "
            "no single takeaway. Ask a more specific question, such as totals by country or the top 10 "
            "tracks by sales, to get a chart and an insight.")


def template_insight(result: QueryResult, spec: ChartSpec) -> str:
    """Safe fallback: a sentence that is true by construction."""
    if spec.chart_type == "kpi":
        return f"The result is {result.rows[0][0]}."
    if is_raw_listing(result):
        return raw_listing_insight(result)
    text = f"The query returned {len(result.rows)} rows."
    if spec.chart_type == "bar" and result.rows:
        x, y = result.columns.index(spec.x), result.columns.index(spec.y)
        top = sorted(result.rows, key=lambda r: r[y] or 0, reverse=True)[:5]
        listed = ", ".join(f"{row[x]} ({row[y]})" for row in top)
        text += f" By {spec.y.replace('_', ' ')}, the top {len(top)} are: {listed}."
    return text


# ---------------------------------------------------------------------------- agent

def report(question: str, result: QueryResult) -> ReportResult:
    title = question.split("\n")[0]  # drop an appended "(Clarification from the user: ...)"
    spec = choose_chart(result, title=title if len(title) <= 80 else title[:77] + "...")
    if not result.rows:
        return ReportResult(chart_spec=spec, insight="No matching data was found for this question.",
                            grounded=True)
    if is_raw_listing(result):
        return ReportResult(chart_spec=spec, insight=raw_listing_insight(result), grounded=True)

    facts = compute_facts(result, spec)
    preview = "\n".join(" | ".join(str(v) for v in row) for row in result.rows[:PREVIEW_ROWS])
    evidence = (f"Columns: {' | '.join(result.columns)}\nRows (first {PREVIEW_ROWS}):\n{preview}\n\n"
                f"Precomputed facts:\n- " + "\n- ".join(facts))
    messages = [SystemMessage(REPORTER_PROMPT), HumanMessage(f"Question: {question}\n\n{evidence}")]

    usage = TokenUsage()
    for attempt in (1, 2):
        # Plain text, not structured output: the answer is one string, so a JSON
        # schema would only add a way to fail (see invoke_text).
        out = invoke_text(messages)
        usage = usage.add(out.usage)
        if out.text is None:
            break
        allowed = evidence + " " + question
        bad = unsupported_numbers(out.text, allowed) + unsupported_scale_words(out.text, allowed)
        if not bad:
            return ReportResult(chart_spec=spec, insight=out.text, grounded=True, usage=usage)
        logger.warning("Insight has unsupported numbers", extra={"numbers": bad, "attempt": attempt})
        messages = [*messages, AIMessage(out.text), HumanMessage(
            f"These numbers or units in your insight are not in the data or facts: {bad}. "
            "Rewrite it using only numbers that appear above, without adding units.")]

    return ReportResult(chart_spec=spec, insight=template_insight(result, spec), grounded=False, usage=usage)
