"""Check that your LLM API key works, and see which models it can use.

    uv run python -m scripts.check_llm            # list models + one test call
    uv run python -m scripts.check_llm --no-call  # only list models

Uses the provider set by LLM_PROVIDER in .env (groq, openrouter or gemini).

Step 1 uses the provider's own SDK (installed with its LangChain package) to
list the models your key can see. Model names change often, so this is how you
confirm the model name in .env is valid.

Step 2 makes one tiny call through app.llm.get_chat_model(), the same factory
the agents use, and prints the token usage. Token counts become
"cost per question" in the eval.
"""

import argparse
import logging

from app.config import get_settings
from app.llm import get_chat_model, with_retries
from app.logging_setup import new_run_id, setup_logging

logger = logging.getLogger(__name__)


def list_models(provider: str, api_key: str) -> list[str]:
    """Model ids the key can use. SDKs are imported here, only when needed."""
    if provider == "groq":
        from groq import Groq

        return sorted(m.id for m in Groq(api_key=api_key).models.list().data)

    if provider == "openrouter":
        from openai import OpenAI

        client = OpenAI(api_key=api_key, base_url=get_settings().openrouter_base_url)
        return sorted(m.id for m in client.models.list())

    from google import genai

    # Keep the client in a variable: if it's garbage-collected mid-loop, its
    # HTTP connection closes and the paged model list can't load the next page.
    client = genai.Client(api_key=api_key)
    names = []
    for model in client.models.list():
        if "generateContent" in (getattr(model, "supported_actions", None) or []):
            names.append(model.name.removeprefix("models/"))
    return sorted(names)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-call", action="store_true", help="skip the test generation call")
    args = parser.parse_args()

    setup_logging()
    new_run_id()
    settings = get_settings()
    try:
        api_key = settings.require_api_key()
    except RuntimeError as error:
        # User-facing: a clear sentence, not a traceback. The log keeps the detail.
        logger.error("LLM check aborted: %s", error)
        raise SystemExit(1)

    models = list_models(settings.llm_provider, api_key)
    print(f"Provider: {settings.llm_provider}. Your key can use {len(models)} models:")
    for name in models:
        marker = "  <-- configured" if name == settings.llm_model else ""
        print(f"  {name}{marker}")
    if settings.llm_model not in models:
        print(f"\nWARNING: model '{settings.llm_model}' is not in that list. "
              "Pick one of the names above and set it in .env.")
        return

    if args.no_call:
        return

    llm = with_retries(get_chat_model())  # rate limiter + retries included
    reply = llm.invoke("Reply with exactly: SQL agent ready")
    # .text joins the text parts (.content can be a list of blocks).
    print(f"\nModel reply: {reply.text!r}")
    # usage_metadata is LangChain's provider-neutral token count.
    print(f"Token usage: {reply.usage_metadata}")
    logger.info("LLM check passed", extra={"model": settings.llm_model, "usage": reply.usage_metadata})


if __name__ == "__main__":
    main()
