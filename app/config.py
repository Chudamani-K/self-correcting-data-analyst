"""Application settings, loaded once from environment variables and `.env`.

Every setting is declared here with a type and a default, and validated at
startup, so a typo in `.env` fails fast. Secrets use `SecretStr`, so an API key
is never printed by accident. Read them with `get_settings()`.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root = the folder that contains the `app` package.
# Using an absolute path means scripts work no matter which folder you run them from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """All configurable values for the project.

    Each field can be overridden by an environment variable with the same name
    in UPPER_CASE (e.g. GEMINI_MODEL=...), or by a line in the `.env` file.
    Real environment variables win over `.env`.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # ignore unrelated variables in .env instead of crashing
    )

    # ---------- LLM ----------
    # Which provider the agents use. Switching is a one-line change in .env.
    #   groq       : free tier allows ~1K requests / 200K tokens per day per model
    #   openrouter : one key for hundreds of models (OpenAI-compatible API);
    #                ":free" models are capped at 50 requests/day, paid ones are cheap
    #   gemini     : free tier for gemini-4-hydrogen is only 20 requests per day
    llm_provider: Literal["groq", "openrouter", "gemini"] = "groq"

    # Groq (https://console.groq.com/keys). Model ids include the publisher prefix.
    groq_api_key: SecretStr | None = None
    groq_model: str = "openai/gpt-oss-120b"

    # OpenRouter (https://openrouter.ai/keys). Same model id as on Groq, so
    # results stay comparable; OpenRouter routes it to one of several hosts.
    openrouter_api_key: SecretStr | None = None
    openrouter_model: str = "openai/gpt-oss-120b"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Gemini. Accept either GOOGLE_API_KEY (what Google's SDK uses) or GEMINI_API_KEY.
    google_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    )
    gemini_model: str = "gemini-4-hydrogen"

    # Keys are optional at load time, so scripts that don't call the LLM
    # (e.g. the data downloader) still work without one.

    # Temperature 0 = as deterministic as possible. None = provider default
    # (some models, e.g. gemini-4-hydrogen, ignore it and warn).
    llm_temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
    # Client-side rate limit (requests per minute), shared by all agents.
    # Groq free tier: 30 RPM but only 8K tokens/minute, and one of our calls
    # is ~1.5K tokens, so ~5 calls/minute is what the token limit allows.
    llm_requests_per_minute: int = Field(default=5, gt=0)
    # How many times to try a call that fails with a TEMPORARY error
    # (per-minute rate limit, 5xx, timeout), with exponential backoff.
    llm_max_attempts: int = Field(default=5, ge=1)
    # Paid prices in USD per 1M tokens, used to report "cost per question".
    # Defaults = Groq gpt-oss-120b (reported Dec 2026; check groq.com/pricing).
    # On a free tier your real cost is $0; this shows what it WOULD cost.
    # Change them together with the model:
    #   OpenRouter gpt-oss-120b 0.09 / 0.36, Gemini 4 Hydrogen 1.50 / 7.50.
    price_input_per_m: float = 0.33
    price_output_per_m: float = 0.71

    @property
    def llm_model(self) -> str:
        """Model name of the active provider."""
        return {"groq": self.groq_model, "openrouter": self.openrouter_model,
                "gemini": self.gemini_model}[self.llm_provider]

    @property
    def llm_label(self) -> str:
        """'provider:model', stored with every eval run. The provider matters:
        the same open model can behave slightly differently on different hosts."""
        return f"{self.llm_provider}:{self.llm_model}"

    # ---------- Paths ----------
    data_dir: Path = PROJECT_ROOT / "data"
    log_dir: Path = PROJECT_ROOT / "logs"

    # ---------- Logging ----------
    log_level: str = "INFO"

    # ---------- Schema Explorer / retrieval ----------
    # Databases with more tables than this get retrieval; smaller ones are
    # shown in full (retrieval can only lose information on a 5-table schema).
    schema_retrieval_min_tables: int = Field(default=10, ge=1)
    # How many tables retrieval returns (before adding foreign-key neighbours).
    schema_top_k: int = Field(default=5, ge=1)

    # ---------- SQL safety ----------
    # Data-quirk notes + join paths in the schema summary.
    # Off until the held-out test split shows it doesn't hurt (docs/schema_profile.md).
    schema_profile: bool = False
    max_rows: int = Field(default=1000, gt=0)
    query_timeout_seconds: float = Field(default=10.0, gt=0)
    max_retries: int = Field(default=3, ge=0)

    # ---------- Human in the loop ----------
    # A table with at least this many rows counts as "large" for the approval
    # check. The biggest Chinook table has ~3,500 rows, so set e.g.
    # LARGE_TABLE_ROWS=2000 in .env to see approval prompts while testing.
    large_table_rows: int = Field(default=100_000, gt=0)
    # How many previous turns of a conversation the Writer sees (memory).
    memory_turns: int = Field(default=3, ge=0)

    # ----- UI -----
    # Where the Streamlit UI finds the FastAPI backend.
    api_url: str = "http://127.0.0.1:8000"

    # ----- Derived paths (properties, so they follow data_dir if you change it) -----
    @property
    def raw_dir(self) -> Path:
        """Downloaded archives and extracted datasets (not committed)."""
        return self.data_dir / "raw"

    @property
    def dbs_dir(self) -> Path:
        """Target analytics databases, e.g. data/dbs/chinook/chinook.sqlite."""
        return self.data_dir / "dbs"

    @property
    def spider_dir(self) -> Path:
        """Extracted Spider release (dev.json, tables.json, database/...)."""
        return self.raw_dir / "spider"

    @property
    def chroma_dir(self) -> Path:
        """Persistent Chroma vector store (schema, few-shot, glossary indexes)."""
        return self.data_dir / "chroma"

    @property
    def app_db_path(self) -> Path:
        """SQLite file for OUR data: run history, eval results, checkpoints."""
        return self.data_dir / "app.db"

    def require_api_key(self) -> str:
        """Return the active provider's API key, or fail with a helpful message.

        Call this only in code that really talks to the LLM.
        """
        if self.llm_provider == "groq":
            key, var, url = self.groq_api_key, "GROQ_API_KEY", "https://console.groq.com/keys"
        elif self.llm_provider == "openrouter":
            key, var, url = self.openrouter_api_key, "OPENROUTER_API_KEY", "https://openrouter.ai/keys"
        else:
            key, var, url = self.google_api_key, "GOOGLE_API_KEY", "https://aistudio.google.com/apikey"
        if key is None or not key.get_secret_value():
            raise RuntimeError(
                f"No API key for LLM_PROVIDER={self.llm_provider}. Put {var}=<your key> "
                f"in .env (get one at {url})."
            )
        return key.get_secret_value()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load settings once and reuse them (cheap 'singleton').

    In tests you can call `get_settings.cache_clear()` after changing env vars.
    """
    return Settings()
