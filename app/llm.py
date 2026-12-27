"""One place to build the chat model (Groq, OpenRouter or Gemini), with rate limiting and retries.

Every agent gets its LLM from here, so provider, model name, rate limit and
retry policy are configured once (in `.env`) instead of in each agent. Agents
only see LangChain's common `BaseChatModel` interface (`invoke`,
`with_structured_output`, `usage_metadata`), so they don't care which
provider is behind it.

Two protections:
  1. Rate limiter (proactive): spaces out requests to stay under the
     requests-per-minute limit.
  2. Retry with exponential backoff and jitter (reactive) for temporary errors
     (429, 5xx, timeout). Permanent errors (400, 401/403) are not retried.

The clients' own `max_retries` is turned off in favour of LangChain's
`.with_retry()`, so the retry policy is the same for every provider.
"""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from app.config import get_settings
from app.schemas import TokenUsage

logger = logging.getLogger(__name__)

# HTTP status codes worth retrying: rate limited, server errors, timeouts.
_TRANSIENT_CODES = ("429", "500", "502", "503", "504")
_TRANSIENT_WORDS = ("rate limit", "resource_exhausted", "unavailable", "deadline", "timeout",
                    "timed out", "overloaded", "connection")

# One limiter shared by every model instance in this process, so the limit
# applies to the total traffic, not per agent.
_rate_limiter: InMemoryRateLimiter | None = None


def _get_rate_limiter() -> InMemoryRateLimiter:
    global _rate_limiter
    if _rate_limiter is None:
        rpm = get_settings().llm_requests_per_minute
        _rate_limiter = InMemoryRateLimiter(
            requests_per_second=rpm / 60,
            check_every_n_seconds=0.1,
            max_bucket_size=1,  # no bursts: evenly spaced requests
        )
    return _rate_limiter


class LLMQuotaExhaustedError(Exception):
    """The DAILY quota (requests or tokens per day) is used up. Retrying minutes
    later won't help. Callers should stop, not keep going."""

    user_message = ("The LLM provider's daily quota is used up. It resets within 24 hours "
                    "(Groq: console.groq.com/settings/limits, OpenRouter: openrouter.ai/settings/credits, "
                    "Gemini: ai.dev/rate-limit).")


def _error_text(error: BaseException) -> str:
    """Message of the error AND the errors it wraps (LangChain wraps the SDK's
    error, and the useful details, like the quota name, are in the inner one)."""
    parts = []
    while error is not None and len(parts) < 5:
        parts.append(str(error))
        error = error.__cause__ or error.__context__
    return " | ".join(parts)


def is_daily_quota_error(error: BaseException) -> bool:
    """True for per-day quota errors. Gemini says '...PerDay...', Groq says
    'tokens per day (TPD)' or 'requests per day (RPD)'. Also covers running
    out of prepaid credits, which likewise needs a person to act."""
    text = _error_text(error)
    lowered = text.lower()
    # OpenRouter says "free-models-per-day", or 402 "insufficient credits" when the
    # balance is used up. Neither gets better by retrying in a few seconds.
    return ("PerDay" in text or "per day" in lowered or "per-day" in lowered
            or "insufficient credits" in lowered)


def is_schema_mismatch_error(error: BaseException) -> bool:
    """True when the provider refused the model's structured output because it
    didn't match the schema (Groq: 400 'tool_use_failed')."""
    text = _error_text(error).lower()
    return "tool_use_failed" in text or "did not match schema" in text


def is_transient_error(error: BaseException) -> bool:
    """Decide whether an exception is worth retrying.

    Different SDK versions raise different exception classes, so we look at the
    status code attribute if there is one, and otherwise at the message text.
    Crude, but easy to read and test.

    A per-MINUTE rate limit (429) is transient: wait and retry.
    A per-DAY quota (also 429!) is not: retrying just wastes time.
    """
    if is_daily_quota_error(error):
        return False
    code = str(getattr(error, "code", "") or getattr(error, "status_code", ""))
    text = _error_text(error).lower()
    transient = code in _TRANSIENT_CODES or any(c in text for c in _TRANSIENT_CODES) \
        or any(word in text for word in _TRANSIENT_WORDS)
    if transient:
        logger.warning("Transient LLM error, will retry: %s", type(error).__name__)
    return transient


def get_chat_model() -> BaseChatModel:
    """Build the configured chat model (no retries yet; see `with_retries`)."""
    settings = get_settings()
    common = {
        "rate_limiter": _get_rate_limiter(),
        "max_retries": 0,  # we handle retries ourselves, below
        "timeout": 120,    # seconds; a hung request becomes a (retryable) timeout
    }
    if settings.llm_temperature is not None:
        common["temperature"] = settings.llm_temperature

    if settings.llm_provider == "groq":
        return ChatGroq(model=settings.groq_model, api_key=settings.require_api_key(), **common)
    if settings.llm_provider == "openrouter":
        # OpenRouter speaks the OpenAI API, so the standard OpenAI client works
        # with a different base_url. No OpenRouter-specific package needed.
        return ChatOpenAI(model=settings.openrouter_model, api_key=settings.require_api_key(),
                          base_url=settings.openrouter_base_url, **common)
    return ChatGoogleGenerativeAI(model=settings.gemini_model,
                                  google_api_key=settings.require_api_key(), **common)


def with_retries(runnable: Runnable) -> Runnable:
    """Wrap any LangChain runnable (model, structured-output model, chain) with
    exponential backoff on transient errors."""
    return runnable.with_retry(
        retry_if_exception_type=is_transient_error,
        wait_exponential_jitter=True,
        # Waits of about 2, 4, 8, 16 s: long enough for a per-minute limit to reset.
        exponential_jitter_params={"initial": 2, "max": 60},
        stop_after_attempt=get_settings().llm_max_attempts,
    )


class StructuredResult(BaseModel):
    """Result of `invoke_structured`. `parsed` is None when generation failed."""

    model_config = {"arbitrary_types_allowed": True}

    parsed: BaseModel | None = None
    usage: TokenUsage = TokenUsage()
    error: str | None = None  # short, non-technical reason when parsed is None


def invoke_structured(schema: type[BaseModel], messages: list[BaseMessage]) -> StructuredResult:
    """Call the LLM and parse its answer into `schema`, with ONE repair attempt.

    1. Ask for structured output (JSON matching the Pydantic schema).
    2. If the reply doesn't parse, show the model its own reply and the
       parsing error, and ask again once. Models usually fix their JSON when
       told exactly what was wrong.
    3. If that fails too, give up gracefully: return parsed=None and an error
       message, never raise to the caller (except for a used-up daily quota,
       which must stop the whole run).
    """
    llm = with_retries(get_chat_model().with_structured_output(schema, include_raw=True))
    usage = TokenUsage()
    for attempt in (1, 2):
        try:
            output = llm.invoke(messages)
        except Exception as error:
            if is_daily_quota_error(error):
                raise LLMQuotaExhaustedError(LLMQuotaExhaustedError.user_message) from error
            if is_schema_mismatch_error(error) and attempt == 1:
                # Some providers (e.g. Groq) check the JSON against the schema on
                # THEIR side and return HTTP 400 instead of the bad JSON. It's the
                # same failure as a parse error, so it gets the same one re-prompt.
                logger.warning("Provider rejected output for %s as not matching the schema", schema.__name__)
                messages = [*messages, HumanMessage(
                    f"Your previous reply did not match the required schema: {_error_text(error)[:500]}. "
                    f"Reply again with valid {schema.__name__} only; check that every field has the right type."
                )]
                continue
            logger.exception("LLM call failed (%s)", schema.__name__)
            return StructuredResult(usage=usage, error="The language model could not be reached.")

        usage = usage.add(TokenUsage.from_message(output["raw"]))
        if output["parsed"] is not None:
            return StructuredResult(parsed=output["parsed"], usage=usage)

        logger.warning("Structured output did not parse (attempt %d): %s", attempt, output["parsing_error"])
        raw_text = getattr(output["raw"], "text", "") or str(output["raw"].content)
        messages = [*messages, AIMessage(raw_text), HumanMessage(
            f"Your reply did not match the required JSON schema ({output['parsing_error']}). "
            f"Reply again with valid JSON for {schema.__name__} only."
        )]
    return StructuredResult(usage=usage, error="The language model's answer could not be understood.")


class TextResult(BaseModel):
    """Result of `invoke_text`. `text` is None when generation failed."""

    text: str | None = None
    usage: TokenUsage = TokenUsage()
    error: str | None = None


def invoke_text(messages: list[BaseMessage]) -> TextResult:
    """Plain-text call: for answers that are just prose (the insight).

    Structured output buys nothing for a single string field, and it adds a
    failure mode: a tool call the provider can reject (gpt-oss on Groq
    sometimes calls the tool "insight" instead of "Insight" -> HTTP 400).
    Never raises, except for a used-up daily quota (like invoke_structured).
    """
    try:
        output = with_retries(get_chat_model()).invoke(messages)
    except Exception as error:
        if is_daily_quota_error(error):
            raise LLMQuotaExhaustedError(LLMQuotaExhaustedError.user_message) from error
        logger.exception("LLM text call failed")
        return TextResult(error="The language model could not be reached.")
    text = (getattr(output, "text", "") or "").strip()
    return TextResult(text=text or None, usage=TokenUsage.from_message(output),
                      error=None if text else "The language model returned an empty answer.")
