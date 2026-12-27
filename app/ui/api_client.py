"""Tiny HTTP client for the FastAPI backend, used by the Streamlit pages.

The UI calls the API instead of importing the graph, so every client uses the
same endpoints, and Streamlit's re-runs never rebuild the graph, checkpointer
or Chroma client.
"""

import httpx

from app.config import get_settings

TIMEOUT = httpx.Timeout(300.0, connect=5.0)  # a question with repairs can take a minute or two


class ApiError(Exception):
    """A message that is safe to show the user as it is."""


def _call(method: str, path: str, **kwargs):
    url = get_settings().api_url.rstrip("/") + path
    try:
        response = httpx.request(method, url, timeout=TIMEOUT, **kwargs)
    except httpx.ConnectError as error:
        raise ApiError(f"Can't reach the API at {get_settings().api_url}. Is it running? "
                       "Start it with: uv run uvicorn app.api.main:app") from error
    except httpx.TimeoutException as error:
        raise ApiError("The request took too long. Please try again.") from error
    if response.status_code >= 400:
        try:
            body = response.json()
        except ValueError:
            body = {}
        detail = body.get("detail", "Unexpected error.")
        if isinstance(detail, list):  # FastAPI validation errors are a list
            detail = "; ".join(item.get("msg", "") for item in detail)
        run_id = body.get("run_id")
        raise ApiError(detail + (f" (run id: {run_id})" if run_id else ""))
    return response.json()


def databases() -> list[str]:
    return _call("GET", "/databases")


def ask(question: str, db_id: str, thread_id: str | None) -> dict:
    return _call("POST", "/ask", json={"question": question, "db_id": db_id, "thread_id": thread_id})


def resume(thread_id: str, answer: str | bool) -> dict:
    return _call("POST", "/resume", json={"thread_id": thread_id, "answer": answer})


def eval_runs() -> list[dict]:
    return _call("GET", "/eval/runs")


def eval_categories(run_id: str) -> dict[str, int]:
    return _call("GET", f"/eval/runs/{run_id}/categories")


def eval_judgements() -> list[dict]:
    return _call("GET", "/eval/judgements")
