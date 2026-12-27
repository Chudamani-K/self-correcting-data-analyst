"""Logging setup: one logger per module, and a run ID on every line.

How to use it in any module:

    import logging
    logger = logging.getLogger(__name__)   # e.g. "app.tools.db"
    logger.info("Opened database", extra={"db_id": "chinook"})

and once, at program start (scripts, API startup, eval runner):

    from app.logging_setup import setup_logging, new_run_id
    setup_logging()
    new_run_id()          # every later log line carries this run ID

Two outputs:
  * Console: short, human-readable lines.
  * logs/app.jsonl: one JSON object per line ("structured" logging), so you
    can later filter all lines of one failed run with a simple script or `jq`.

The run ID is held in a `contextvars.ContextVar`, so concurrent requests
(threads or asyncio tasks) never see each other's ID.
"""

import json
import logging
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone

from app.config import get_settings

# "-" means "no run started yet" (e.g. during startup).
_run_id: ContextVar[str] = ContextVar("run_id", default="-")

# Attributes every LogRecord has. Anything else came from `extra={...}`.
_STANDARD_ATTRS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "run_id"}


def new_run_id() -> str:
    """Start a new run: generate a short ID, store it for this context, return it."""
    run_id = uuid.uuid4().hex[:12]
    _run_id.set(run_id)
    return run_id


def set_run_id(run_id: str) -> None:
    """Re-use an existing run ID (e.g. when resuming a paused graph run)."""
    _run_id.set(run_id)


def get_run_id() -> str:
    return _run_id.get()


class RunIdFilter(logging.Filter):
    """Copies the current run ID onto every log record, so formatters can print it."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = _run_id.get()
        return True  # never drop records, only enrich them


class JsonFormatter(logging.Formatter):
    """Formats a record as one JSON line, including any `extra={...}` fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "run_id": getattr(record, "run_id", "-"),
            "msg": record.getMessage(),
        }
        # Add structured fields passed via `extra=`.
        for key, value in vars(record).items():
            if key not in _STANDARD_ATTRS:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        # default=str: never crash logging because a value isn't JSON-serialisable.
        return json.dumps(payload, default=str, ensure_ascii=False)


_configured = False


def setup_logging(level: str | None = None) -> None:
    """Configure the root logger once. Safe to call multiple times."""
    global _configured
    if _configured:
        return

    settings = get_settings()
    settings.log_dir.mkdir(parents=True, exist_ok=True)

    console = logging.StreamHandler()
    console.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | run=%(run_id)s | %(message)s",
                          datefmt="%H:%M:%S")
    )

    json_file = logging.FileHandler(settings.log_dir / "app.jsonl", encoding="utf-8")
    json_file.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.setLevel(level or settings.log_level)
    for handler in (console, json_file):
        # Filter on the handler (not the logger) so records from ALL loggers get a run_id.
        handler.addFilter(RunIdFilter())
        root.addHandler(handler)

    # Third-party libraries are chatty at INFO; keep only their warnings.
    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "urllib3", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True
