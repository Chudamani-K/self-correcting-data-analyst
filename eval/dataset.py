"""Evaluation questions: load Spider dev and pick a fixed, reproducible sample.

Why a saved sample file (eval/data/spider_dev_sample_<n>.json)?
  Every configuration (baseline, + explorer, + debugger, + retrieval) must be
  scored on EXACTLY the same questions, otherwise the comparison is meaningless.
  We sample once with a fixed seed and save the IDs, so the sample survives
  code changes and you can inspect it.

We also drop questions whose gold SQL fails or times out on our setup: we
can't score a prediction against a gold answer we can't compute.
"""

import json
import logging
import random
import sqlite3

from pydantic import BaseModel

from app.config import PROJECT_ROOT, get_settings
from app.tools.db import QueryTimeoutError, run_query

logger = logging.getLogger(__name__)

SAMPLE_DIR = PROJECT_ROOT / "eval" / "data"


class EvalQuestion(BaseModel):
    question_id: int  # index in Spider's dev.json, stable across runs
    db_id: str
    question: str
    gold_sql: str


def load_spider_dev() -> list[EvalQuestion]:
    path = get_settings().spider_dir / "dev.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `uv run python -m scripts.download_data` first.")
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalQuestion(question_id=i, db_id=item["db_id"], question=item["question"], gold_sql=item["query"])
        for i, item in enumerate(raw)
    ]


def _gold_runs(q: EvalQuestion) -> bool:
    try:
        run_query(q.db_id, q.gold_sql, max_rows=10_000, timeout_seconds=10)
        return True
    except (sqlite3.Error, QueryTimeoutError) as error:
        logger.warning("Skipping question %d: gold SQL fails (%s)", q.question_id, error)
        return False


def load_sample(n: int, seed: int = 42) -> list[EvalQuestion]:
    """Return the saved sample of size n, creating it on first use."""
    path = SAMPLE_DIR / f"spider_dev_sample_{n}.json"
    if path.exists():
        return [EvalQuestion(**item) for item in json.loads(path.read_text(encoding="utf-8"))]

    questions = load_spider_dev()
    shuffled = random.Random(seed).sample(questions, k=len(questions))  # deterministic shuffle
    sample = []
    for q in shuffled:
        if _gold_runs(q):
            sample.append(q)
        if len(sample) == n:
            break
    sample.sort(key=lambda q: q.question_id)

    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([q.model_dump() for q in sample], indent=2), encoding="utf-8")
    logger.info("Created eval sample %s with %d questions", path.name, len(sample))
    return sample


# ----------------------------------------------------------------------------- fresh splits
# The 50-question sample was used for the error analysis (docs/error_analysis.md),
# so a change designed from it can't be fairly measured on it. Two new,
# disjoint splits come from the OTHER Spider dev questions:
#   tune  : look at its failures while building a change
#   test  : run once per finished change; never read its failures before deciding
# The 50 stay as a regression check ("did anything break?").
SPLIT_SIZES = {"tune": 100, "test": 200}
SPLIT_SEED = 2026  # different from the sample's seed (42); fixed so the splits never change


def split_path(name: str):
    return SAMPLE_DIR / f"spider_dev_{name}_{SPLIT_SIZES[name]}.json"


def seen_question_ids() -> set[int]:
    """IDs in any saved spider_dev_sample_*.json: questions already used for decisions."""
    seen: set[int] = set()
    for path in SAMPLE_DIR.glob("spider_dev_sample_*.json"):
        seen |= {item["question_id"] for item in json.loads(path.read_text(encoding="utf-8"))}
    return seen


def load_split(name: str) -> list[EvalQuestion]:
    """Return the 'tune' or 'test' split, creating both on first use."""
    if name not in SPLIT_SIZES:
        raise ValueError(f"Unknown split {name!r}; choose from {sorted(SPLIT_SIZES)}")
    path = split_path(name)
    if not path.exists():
        _create_splits()
    return [EvalQuestion(**item) for item in json.loads(path.read_text(encoding="utf-8"))]


def _create_splits() -> None:
    if any(split_path(name).exists() for name in SPLIT_SIZES):
        # Never regenerate one split alone: it could then overlap the other.
        raise RuntimeError("One split file exists without the other; restore it instead of regenerating.")
    seen = seen_question_ids()
    pool = [q for q in load_spider_dev() if q.question_id not in seen]
    shuffled = random.Random(SPLIT_SEED).sample(pool, k=len(pool))
    usable = (q for q in shuffled if _gold_runs(q))
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for name, size in SPLIT_SIZES.items():  # tune first, then test: disjoint by construction
        split = sorted((next(usable) for _ in range(size)), key=lambda q: q.question_id)
        split_path(name).write_text(json.dumps([q.model_dump() for q in split], indent=2), encoding="utf-8")
        logger.info("Created split %s: %d questions (excluded %d seen ones)", name, size, len(seen))


def load_questions(question_set: str) -> list[EvalQuestion]:
    """Questions for a run's question set: 'sample_50' (the original sample), 'tune' or 'test'."""
    if question_set.startswith("sample_"):
        return load_sample(int(question_set.removeprefix("sample_")))
    return load_split(question_set)
