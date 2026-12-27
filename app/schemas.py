"""Pydantic models shared by agents, graph and eval.

They do two jobs:
  * Structured output: we pass the model class to the LLM
    (`llm.with_structured_output(SqlCandidate)`), the LLM returns JSON matching
    the schema, and LangChain parses it into a validated Python object.
    The `description=` of each Field is sent to the LLM, so it is part of the prompt.
  * Typed data between components, so a typo in a field name is caught early.
"""

from pydantic import BaseModel, Field


class SqlCandidate(BaseModel):
    """What the Query Writer returns: one SQL query plus a short explanation."""

    sql: str = Field(description="A single SQLite SELECT statement that answers the question. No markdown.")
    explanation: str = Field(description="One short sentence describing what the query computes.")


class TokenUsage(BaseModel):
    """Token counts for one or more LLM calls (used for cost per question)."""

    input_tokens: int = 0
    output_tokens: int = 0  # includes "thinking" tokens, which are billed as output

    def add(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(input_tokens=self.input_tokens + other.input_tokens,
                          output_tokens=self.output_tokens + other.output_tokens)

    @classmethod
    def from_message(cls, message) -> "TokenUsage":
        """Read LangChain's provider-neutral `usage_metadata` from an AIMessage."""
        usage = getattr(message, "usage_metadata", None) or {}
        return cls(input_tokens=usage.get("input_tokens", 0),
                   output_tokens=usage.get("output_tokens", 0))


# ---------------------------------------------------------------------------
# Schema Explorer output
# ---------------------------------------------------------------------------

class ColumnInfo(BaseModel):
    name: str
    type: str = ""            # declared SQLite type; can be empty (SQLite is loosely typed)
    primary_key: bool = False
    examples: list[str] = []  # a few distinct real values, shortened
    notes: list[str] = []     # data quirks from app/tools/column_profile.py (empty: none, or profiling off)


class ForeignKey(BaseModel):
    column: str
    ref_table: str
    ref_column: str


class TableInfo(BaseModel):
    name: str
    row_count: int
    columns: list[ColumnInfo]
    foreign_keys: list[ForeignKey] = []

    def to_prompt_text(self) -> str:
        """Compact text for the LLM prompt, e.g.

        Table Pets (14 rows)
          PetID INTEGER PK  e.g. 2001, 2002, 2003
          PetType VARCHAR(20)  e.g. 'cat', 'dog'
          FK: Has_Pet.PetID -> Pets.PetID
        """
        lines = [f"Table {self.name} ({self.row_count} rows)"]
        for col in self.columns:
            pk = " PK" if col.primary_key else ""
            examples = f"  e.g. {', '.join(col.examples)}" if col.examples else ""
            lines.append(f"  {col.name} {col.type}{pk}{examples}".rstrip())
            for note in col.notes:
                lines.append(f"    note: {note}")
        for fk in self.foreign_keys:
            lines.append(f"  FK: {self.name}.{fk.column} -> {fk.ref_table}.{fk.ref_column}")
        return "\n".join(lines)


class SchemaSummary(BaseModel):
    """What the Schema Explorer hands to the Query Writer."""

    db_id: str
    tables: list[TableInfo]
    total_tables: int          # tables in the whole database
    retrieved: bool = False    # True if `tables` is a retrieved subset, not all tables
    join_paths: list[str] = []  # multi-step FK paths between shown tables (profiling on only)

    def to_prompt_text(self) -> str:
        header = f"Database '{self.db_id}'"
        if self.retrieved:
            header += f" (showing the {len(self.tables)} most relevant of {self.total_tables} tables)"
        text = header + "\n\n" + "\n\n".join(t.to_prompt_text() for t in self.tables)
        if self.join_paths:
            text += "\n\nJoin paths between tables with no direct foreign key:\n" + "\n".join(
                f"  {path}" for path in self.join_paths)
        return text


# ---------------------------------------------------------------------------
# Query Writer and Executor/Debugger
# ---------------------------------------------------------------------------

class QueryPlan(BaseModel):
    """The Writer's short plan, written BEFORE the SQL (a cheap form of
    "think step by step" that we can also show to the user)."""

    steps: list[str] = Field(description="2-5 short steps: which tables, joins, filters, grouping, ordering.")
    ambiguous: bool = Field(
        default=False,
        description="True only if the question can't be answered without asking the user "
                    "(e.g. an undefined business term or a missing time range).")
    clarifying_question: str | None = Field(
        default=None, description="If ambiguous: one short question to ask the user. Otherwise null.")


class WriterOutput(BaseModel):
    """Structured output of the Writer: plan first, then SQL."""

    plan: QueryPlan
    sql: str = Field(description="A single SQLite SELECT statement that answers the question. "
                                 "Empty string if the question is ambiguous. No markdown.")
    explanation: str = Field(description="One short sentence describing what the query computes.")


class Diagnosis(BaseModel):
    """The Debugger's verdict on a failed attempt, sent back to the Writer."""

    category: str = Field(description="Failure category (given; repeat it).")
    explanation: str = Field(description="One or two sentences: what is wrong with the query and why.")
    fix_instruction: str = Field(description="A concrete instruction for rewriting the query, "
                                             "naming the exact tables/columns/values to use.")


class SqlAttempt(BaseModel):
    """One Writer attempt and what happened to it. The list of these is the
    'attempt history' shown in the UI and in the failure report."""

    sql: str
    category: str              # 'ok', 'syntax_error', 'unknown_column_or_table', 'empty_result', ...
    error: str | None = None   # database or validator message
    row_count: int | None = None
    diagnosis: Diagnosis | None = None
