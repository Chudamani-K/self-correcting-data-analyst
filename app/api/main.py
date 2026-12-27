"""FastAPI backend: the agent over HTTP.

    uv run uvicorn app.api.main:app --reload        # then open http://127.0.0.1:8000/docs

Endpoints
  GET  /health                     liveness check
  GET  /databases                  db_ids you can ask about
  POST /ask                        new question (new or existing conversation)
  POST /resume                     answer a paused run (clarification text / approval true|false)
  GET  /threads/{thread_id}        current state of a conversation (e.g. after a page refresh)
  GET  /eval/runs                  eval runs with their metrics
  GET  /eval/runs/{run_id}/categories   failure-category counts of one run
  GET  /eval/judgements            insight-judge runs

How "resume after interrupt" works over HTTP (which keeps no state between requests):
  1. POST /ask -> the graph pauses at interrupt(); the SqliteSaver has already
     saved the run under its thread_id. The response has status
     "needs_clarification" (or an approval interrupt) and the thread_id.
  2. The request ends. Nothing is held in memory; the server could even restart.
  3. POST /resume {thread_id, answer} -> Command(resume=answer) on that thread:
     LangGraph loads the checkpoint and continues from the paused node.

Endpoints are plain `def`, not `async def`: the graph makes blocking calls
(LLM over HTTP, SQLite), and FastAPI runs `def` endpoints in a thread pool, so
one slow question doesn't block the others. (With `async def`, a blocking
call would freeze the whole server.)
"""

import logging

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app.api.models import AskRequest, ErrorResponse, ResumeRequest, TurnResponse
from app.graph import workflow
from app.llm import LLMQuotaExhaustedError
from app.logging_setup import new_run_id, setup_logging
from app.tools.db import DatabaseNotFoundError, list_databases
from eval import store

setup_logging()
logger = logging.getLogger(__name__)

app = FastAPI(title="Self-Correcting Data Analyst Agent", version="0.6.0")


@app.middleware("http")
async def assign_run_id(request: Request, call_next):
    """One run id per request, set BEFORE the endpoint runs.

    Setting it inside the endpoint isn't enough: `def` endpoints run in a worker
    thread with a COPY of the context, so the error handlers (which run outside
    that thread) would still see "-". request.state carries it to them.
    """
    request.state.run_id = new_run_id()  # copied into the endpoint's thread, so logs carry it
    response = await call_next(request)
    response.headers["X-Run-Id"] = request.state.run_id
    return response


def _run_id(request: Request) -> str | None:
    return getattr(request.state, "run_id", None)

# ----------------------------------------------------------------------------- errors
# Users get a short, non-technical message plus the run_id. The full traceback
# goes only to the log (logs/app.jsonl), found by that run_id.


@app.exception_handler(LLMQuotaExhaustedError)
def quota_exhausted(request: Request, error: LLMQuotaExhaustedError) -> JSONResponse:
    logger.warning("LLM quota exhausted", extra={"path": request.url.path})
    return JSONResponse(status_code=503, content=ErrorResponse(detail=str(error), run_id=_run_id(request)).model_dump())


@app.exception_handler(DatabaseNotFoundError)
def database_not_found(request: Request, error: DatabaseNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content=ErrorResponse(
        detail="That database doesn't exist. GET /databases lists the available ones.").model_dump())


@app.exception_handler(Exception)
def unexpected_error(request: Request, error: Exception) -> JSONResponse:
    logger.exception("Unhandled error", extra={"path": request.url.path})
    return JSONResponse(status_code=500, content=ErrorResponse(
        detail="Something went wrong on our side. Please try again; if it keeps happening, "
               "report the run id.", run_id=_run_id(request)).model_dump())


# ----------------------------------------------------------------------------- agent

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/databases")
def databases() -> list[str]:
    return list_databases()


@app.post("/ask", response_model=TurnResponse, responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
def ask(body: AskRequest) -> TurnResponse:
    if body.db_id not in list_databases():
        raise DatabaseNotFoundError(body.db_id)
    logger.info("Ask", extra={"db_id": body.db_id, "thread_id": body.thread_id, "question": body.question})
    turn = workflow.ask(body.question, body.db_id, body.thread_id)
    logger.info("Ask finished", extra={"status": turn.state.status, "paused": turn.interrupt is not None})
    return TurnResponse.from_turn(turn)


@app.post("/resume", response_model=TurnResponse,
          responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}})
def resume(body: ResumeRequest) -> TurnResponse:
    current = workflow.get_thread(body.thread_id)
    if current is None:
        raise HTTPException(404, "Unknown conversation. Start one with POST /ask.")
    if current.interrupt is None:
        # Resuming a run that isn't paused would make LangGraph start it again.
        raise HTTPException(409, "This conversation isn't waiting for an answer.")
    if current.interrupt["type"] == "approval" and not isinstance(body.answer, bool):
        raise HTTPException(422, "An approval needs answer: true or false.")
    if current.interrupt["type"] == "clarification" and not isinstance(body.answer, str):
        raise HTTPException(422, "A clarification needs a text answer.")
    logger.info("Resume", extra={"thread_id": body.thread_id, "interrupt": current.interrupt["type"]})
    return TurnResponse.from_turn(workflow.resume(body.thread_id, body.answer))


@app.get("/threads/{thread_id}", response_model=TurnResponse, responses={404: {"model": ErrorResponse}})
def get_thread(thread_id: str) -> TurnResponse:
    current = workflow.get_thread(thread_id)
    if current is None:
        raise HTTPException(404, "Unknown conversation.")
    return TurnResponse.from_turn(current)


# ----------------------------------------------------------------------------- eval

@app.get("/eval/runs")
def eval_runs() -> list[dict]:
    return store.run_summaries()


@app.get("/eval/runs/{run_id}/categories")
def eval_categories(run_id: str) -> dict[str, int]:
    if store.get_run(run_id) is None:
        raise HTTPException(404, "Unknown eval run.")
    return store.category_counts(run_id)


@app.get("/eval/judgements")
def eval_judgements() -> list[dict]:
    return store.judgement_summaries()
