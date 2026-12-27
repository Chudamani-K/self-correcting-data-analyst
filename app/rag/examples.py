"""Few-shot retrieval: find solved question -> SQL examples similar to a new question.

Two example pools, both in one Chroma collection ("fewshot_examples"):
  * curated : example pairs for OUR databases
              (app/rag/curated/<db_id>_examples.json). Used when the question's
              database has some: same schema, so the SQL can be copied closely.
  * spider_train : Spider's 7,000 training questions. Used for databases with no
              curated examples (the Spider eval). They come from OTHER databases,
              so they teach SQL *patterns* ("for each X, the Y with the most Z"),
              not table names; the prompt says so.

Leakage guard for the eval:
  1. Spider's train and dev sets use disjoint databases (checked by a test), so a
     train example can never contain a dev database's tables or answers.
  2. On top of that, any train example whose question text equals a dev question
     is never indexed (6 generic ones like "How many singers are there?").
  3. The eval never adds dev questions to the pool.

Vector search matches questions of the same shape that use different words.
"""

import json
import logging
import re
from functools import lru_cache
from pathlib import Path

from app.config import get_settings
from app.rag.chroma import get_collection

logger = logging.getLogger(__name__)

COLLECTION_NAME = "fewshot_examples"
CURATED_DIR = Path(__file__).parent / "curated"
INDEX_VERSION = "v1"  # bump to force a re-index after changing the pools or the guard


def normalise(question: str) -> str:
    """Lower-case, single spaces, no trailing punctuation: for exact-match leakage checks."""
    return re.sub(r"\s+", " ", question.strip().lower()).rstrip(" ?.!")


def curated_examples(db_id: str) -> list[dict]:
    path = CURATED_DIR / f"{db_id}_examples.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def spider_train_examples() -> list[dict]:
    """Spider train examples, minus any whose question also appears in Spider dev."""
    spider_dir = get_settings().spider_dir
    train_path, dev_path = spider_dir / "train_spider.json", spider_dir / "dev.json"
    if not train_path.exists():
        logger.warning("No %s: run scripts.download_data; few-shot uses curated examples only", train_path)
        return []
    banned = {normalise(item["question"]) for item in json.loads(dev_path.read_text(encoding="utf-8"))}
    train = json.loads(train_path.read_text(encoding="utf-8"))
    kept = [{"db_id": t["db_id"], "question": t["question"], "sql": t["query"]}
            for t in train if normalise(t["question"]) not in banned]
    logger.info("Few-shot pool: %d Spider train examples (%d dropped as dev duplicates)",
                len(kept), len(train) - len(kept))
    return kept


@lru_cache(maxsize=1)
def ensure_indexed() -> None:
    """Embed both pools once (about a minute for 7,000 examples on a laptop CPU)."""
    collection = get_collection(COLLECTION_NAME)
    if collection.get(where={"version": INDEX_VERSION}, limit=1)["ids"]:
        return
    if collection.count():  # an older version: rebuild from scratch
        get_collection.cache_clear()
        from app.rag.chroma import get_client
        get_client().delete_collection(COLLECTION_NAME)
        collection = get_collection(COLLECTION_NAME)

    rows = [dict(e, db_id=db_id, source="curated")
            for db_id in ("chinook",) for e in curated_examples(db_id)]
    rows += [dict(e, source="spider_train") for e in spider_train_examples()]
    for start in range(0, len(rows), 1000):  # Chroma limits the batch size
        batch = rows[start:start + 1000]
        collection.add(
            ids=[f"{r['source']}::{start + i}" for i, r in enumerate(batch)],
            documents=[r["question"] for r in batch],  # we search by question similarity
            metadatas=[{"db_id": r["db_id"], "sql": r["sql"], "source": r["source"],
                        "version": INDEX_VERSION} for r in batch],
        )
    logger.info("Indexed few-shot examples", extra={"count": len(rows)})


def retrieve_examples(question: str, db_id: str, k: int = 3) -> list[dict]:
    """The k most similar solved examples: curated ones for this database if it has
    any, otherwise Spider train examples (from other databases)."""
    ensure_indexed()
    if curated_examples(db_id):
        where = {"$and": [{"source": "curated"}, {"db_id": db_id}]}
    else:
        where = {"source": "spider_train"}
    result = get_collection(COLLECTION_NAME).query(query_texts=[question], n_results=k, where=where)
    return [{"question": doc, "sql": meta["sql"], "db_id": meta["db_id"], "source": meta["source"]}
            for doc, meta in zip(result["documents"][0], result["metadatas"][0])]


def examples_to_prompt(examples: list[dict], db_id: str) -> str:
    if not examples:
        return ""
    other_db = any(e["db_id"] != db_id for e in examples)
    header = ("Similar solved examples from OTHER databases. Copy the SQL pattern, never their table "
              "or column names:" if other_db else "Similar solved examples for this database:")
    body = "\n\n".join(f"Q: {e['question']}\nSQL: {e['sql']}" for e in examples)
    return f"{header}\n{body}"
