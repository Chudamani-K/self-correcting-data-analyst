"""Agent 2: Query Planner/Writer.

It has two entry points:
  * `write_sql_one_shot`: the one-shot BASELINE, kept unchanged so the eval
    comparison stays fair.
  * `write_sql`: the graph version. It writes a short plan and then the
    SQL, can flag an ambiguous question, and on a retry it sees every previous
    attempt with the Debugger's diagnosis.

The one-shot baseline is deliberately naive:
  * The prompt gets the raw `CREATE TABLE` statements of the whole database.
    No sample rows, no key summary, no retrieval (that's the Schema Explorer).
  * One LLM call. If the SQL is wrong, nobody fixes it (that's the Debugger loop).
  * No plan step and no clarification questions (the graph version adds them).

The graph version extends the same agent instead of adding another one.
"""

import logging

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from app.llm import (LLMQuotaExhaustedError, get_chat_model, invoke_structured, is_daily_quota_error,
                     with_retries)
from app.schemas import SqlAttempt, SqlCandidate, TokenUsage, WriterOutput

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert data analyst who writes SQLite queries.
Rules:
- Write exactly ONE SQLite SELECT statement that answers the question.
- Use only tables and columns that appear in the schema below. Never invent names.
- Return only the columns the question asks for, in the order it asks for them.
- Do not add LIMIT unless the question asks for a specific number of rows.
"""

USER_TEMPLATE = """Database schema:
{schema}

Question: {question}"""


class WriterResult(BaseModel):
    """Output of one Writer call. `candidate` is None if generation failed."""

    candidate: SqlCandidate | None = None
    usage: TokenUsage = TokenUsage()
    error: str | None = None  # short, non-technical reason when candidate is None


def write_sql_one_shot(question: str, schema_ddl: str) -> WriterResult:
    """Ask the LLM for SQL in a single call, given the full schema DDL."""
    # include_raw=True returns {"raw": AIMessage, "parsed": SqlCandidate | None,
    # "parsing_error": Exception | None}. We need "raw" for token usage, and
    # "parsing_error" tells us when the model's JSON didn't fit the schema.
    llm = with_retries(get_chat_model().with_structured_output(SqlCandidate, include_raw=True))
    messages = [
        SystemMessage(SYSTEM_PROMPT),
        HumanMessage(USER_TEMPLATE.format(schema=schema_ddl, question=question)),
    ]

    try:
        output = llm.invoke(messages)
    except Exception as error:  # retries exhausted, or a permanent API error
        if is_daily_quota_error(error):
            # Not this question's fault: stop the whole run instead of failing every question.
            logger.error("Daily LLM quota exhausted")
            raise LLMQuotaExhaustedError(LLMQuotaExhaustedError.user_message) from error
        logger.exception("LLM call failed in writer")
        return WriterResult(error=f"LLM call failed: {type(error).__name__}")

    usage = TokenUsage.from_message(output["raw"])
    if output["parsed"] is None:
        # No re-prompt fallback here: the baseline just records the failure.
        logger.warning("Structured output did not parse: %s", output["parsing_error"])
        return WriterResult(usage=usage, error="Model output could not be parsed")

    candidate: SqlCandidate = output["parsed"]
    logger.info("Writer produced SQL", extra={"sql": candidate.sql, **usage.model_dump()})
    return WriterResult(candidate=candidate, usage=usage)


# ---------------------------------------------------------------------------
# Graph version: plan + SQL, with repair feedback
# ---------------------------------------------------------------------------

GRAPH_SYSTEM_PROMPT = """You are an expert data analyst who writes SQLite queries.
First write a short plan, then the SQL.
Rules:
- Write exactly ONE SQLite SELECT statement. Never modify data.
- Use ONLY tables and columns from the schema below. Never invent names.
- Use the example values to match literal values exactly (case, spaces, spelling).
- Return only the columns the question asks for, in the order it asks for them.
- Do not add LIMIT unless the question asks for a specific number of rows.
{ambiguity_rule}"""

AMBIGUITY_ALLOWED = """- If the question cannot be answered without more information from the user
  (an undefined business term, a missing time range, two very different readings),
  set plan.ambiguous = true, ask ONE clarifying question, and leave sql empty.
  Do not flag ambiguity for minor details: make a reasonable assumption instead."""

AMBIGUITY_FORBIDDEN = """- Never ask for clarification: always make the most reasonable assumption."""


def _format_attempts(attempts: list[SqlAttempt]) -> str:
    """Previous failed attempts, newest last, for the repair prompt."""
    blocks = []
    for number, attempt in enumerate(attempts, start=1):
        block = f"Attempt {number}:\n{attempt.sql}\nResult: {attempt.category}"
        if attempt.error:
            block += f" ({attempt.error})"
        if attempt.diagnosis:
            block += (f"\nDiagnosis: {attempt.diagnosis.explanation}"
                      f"\nFix: {attempt.diagnosis.fix_instruction}")
        blocks.append(block)
    return "\n\n".join(blocks)


class GraphWriterResult(BaseModel):
    output: WriterOutput | None = None
    usage: TokenUsage = TokenUsage()
    error: str | None = None


# Follow-ups: the hard part is a pronoun ("their", "those") that points at the
# ROWS of the previous answer. Without this rule the model re-derives the
# question from scratch and silently widens it to every customer.
FOLLOW_UP_RULES = """The question below may be a follow-up to the most recent answer.
- If it refers to that answer's rows ("their", "them", "those", "these", "that", "the same"),
  keep exactly the same entities: reuse the earlier SQL as a CTE, e.g.
  WITH previous AS (<earlier SQL>) ... WHERE x.CustomerId IN (SELECT CustomerId FROM previous).
  Never widen the answer to all rows.
- If it changes the grouping or adds a detail ("now by month", "add their country"), start from
  the earlier SQL and keep its filters, ordering limits and entities.
- If it is a new, unrelated question, ignore the earlier ones."""


KNOWLEDGE_RULES = """A term defined in the business glossary is NOT ambiguous: use its definition.
Examples show useful SQL patterns; the schema above is the only source of table and column names."""


def write_sql(question: str, schema_text: str, attempts: list[SqlAttempt],
              allow_clarification: bool = True, conversation_text: str = "",
              knowledge_text: str = "") -> GraphWriterResult:
    """Plan and write SQL. If `attempts` is non-empty, this is a repair round.

    `conversation_text` lists earlier questions of the same conversation with
    their final SQL, so a follow-up like "now break that down by month" can
    start from the previous query (conversation memory).
    """
    rule = AMBIGUITY_ALLOWED if allow_clarification and not attempts else AMBIGUITY_FORBIDDEN
    user = USER_TEMPLATE.format(schema=schema_text, question=question)
    if knowledge_text:
        # Glossary + few-shot examples (config 4). They go BEFORE the question, so
        # the question stays the last thing the model reads.
        user = user.replace(f"Question: {question}", f"{knowledge_text}\n\n{KNOWLEDGE_RULES}\n\nQuestion: {question}")
    if conversation_text:
        user = (f"Earlier in this conversation (oldest first):\n{conversation_text}\n\n"
                + FOLLOW_UP_RULES + "\n\n" + user)
    if attempts:
        user += ("\n\nYour previous attempts failed. Write a corrected query that follows the "
                 "latest fix instruction. Never change filter values the user asked for. "
                 "If the diagnosis says the query is correct, return it unchanged.\n\n"
                 + _format_attempts(attempts))

    result = invoke_structured(WriterOutput, [
        SystemMessage(GRAPH_SYSTEM_PROMPT.format(ambiguity_rule=rule)),
        HumanMessage(user),
    ])
    if result.parsed is None:
        return GraphWriterResult(usage=result.usage, error=result.error)

    output: WriterOutput = result.parsed
    output.sql = _strip_code_fences(output.sql)
    logger.info("Writer produced SQL", extra={"sql": output.sql, "repair_round": len(attempts),
                                              "ambiguous": output.plan.ambiguous})
    return GraphWriterResult(output=output, usage=result.usage)


def _strip_code_fences(sql: str) -> str:
    """Models sometimes wrap SQL in ```sql fences even when told not to."""
    sql = sql.strip()
    if sql.startswith("```"):
        sql = sql.strip("`").removeprefix("sql").strip()
    return sql
