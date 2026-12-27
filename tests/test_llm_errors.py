"""Which LLM errors are retried, and which stop the run (no network needed)."""

from app.llm import is_daily_quota_error, is_transient_error


def _wrapped(inner_message: str) -> Exception:
    """Mimic LangChain wrapping the SDK error: details live in __cause__."""
    try:
        try:
            raise RuntimeError(inner_message)
        except RuntimeError as inner:
            raise Exception("GoogleRateLimitError") from inner
    except Exception as outer:
        return outer


def test_per_minute_rate_limit_is_retried():
    assert is_transient_error(_wrapped("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerMinutePerProject"))


def test_daily_quota_is_not_retried():
    error = _wrapped("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    assert is_daily_quota_error(error)
    assert not is_transient_error(error)


def test_server_overload_is_retried():
    assert is_transient_error(RuntimeError("503 UNAVAILABLE: model overloaded"))


def test_bad_request_is_not_retried():
    assert not is_transient_error(RuntimeError("400 INVALID_ARGUMENT: bad schema"))


def test_provider_schema_rejection_is_detected_and_not_retried_blindly():
    from app.llm import is_schema_mismatch_error

    error = RuntimeError("Error code: 400 - {'code': 'tool_use_failed', 'message': 'parameters for tool "
                         "WriterOutput did not match schema: /plan expected object'}")
    assert is_schema_mismatch_error(error)
    assert not is_transient_error(error)  # re-prompted instead (see invoke_structured)


def test_invoke_structured_reprompts_after_schema_rejection(monkeypatch):
    """First call is rejected by the provider, second succeeds: the caller gets a result."""
    from langchain_core.messages import AIMessage

    from app import llm
    from app.schemas import SqlCandidate

    calls = []

    class FakeModel:
        def invoke(self, messages):
            calls.append(messages)
            if len(calls) == 1:
                raise RuntimeError("400 tool_use_failed: did not match schema")
            return {"raw": AIMessage(""), "parsed": SqlCandidate(sql="SELECT 1", explanation="x"),
                    "parsing_error": None}

    class FakeChat:
        def with_structured_output(self, schema, include_raw):
            return FakeModel()

    monkeypatch.setattr(llm, "get_chat_model", lambda: FakeChat())
    monkeypatch.setattr(llm, "with_retries", lambda runnable: runnable)
    result = llm.invoke_structured(SqlCandidate, [])
    assert result.parsed.sql == "SELECT 1"
    assert len(calls) == 2 and "did not match" in calls[1][-1].content
