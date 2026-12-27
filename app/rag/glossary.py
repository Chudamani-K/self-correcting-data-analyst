"""Business glossary retrieval: map business words ("revenue", "active customer")
to their definition in THIS database's columns.

The schema says `Invoice.Total`; the user says "revenue". A glossary records the
agreed meaning of such words once (app/rag/curated/<db_id>_glossary.json), so
the Writer doesn't have to guess or ask.

Retrieval: each entry is one Chroma document made of its term and aliases
only ("active customer; current customers; customers who still buy"); the
definition rides along as metadata. Embedding the long definition too (with its
SQL) diluted the match: "How many active customers" ranked "active customer"
3rd at distance 0.69; with term + aliases it's 1st at 0.27. A question gets the
entries closer than MAX_DISTANCE: unlike few-shot examples, an unrelated
glossary entry is noise, so we use a threshold instead of a fixed top-k.

Spider's databases have no glossary (writing one after reading the eval
questions would leak answers), so this component is inactive on the Spider eval.
"""

import json
import logging
from functools import lru_cache
from pathlib import Path

from app.rag.chroma import get_collection

logger = logging.getLogger(__name__)

COLLECTION_NAME = "glossary"
CURATED_DIR = Path(__file__).parent / "curated"
MAX_DISTANCE = 0.55  # cosine distance, chosen using ~10 Chinook questions (see the tests)
MAX_ENTRIES = 3


def glossary_entries(db_id: str) -> list[dict]:
    path = CURATED_DIR / f"{db_id}_glossary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _document(entry: dict) -> str:
    """What we embed: the words people use, not the definition."""
    return "; ".join([entry["term"], *entry.get("aliases", [])])


def _prompt_line(entry_term: str, definition: str) -> str:
    return f"{entry_term}: {definition}"


@lru_cache(maxsize=32)
def ensure_indexed(db_id: str) -> int:
    """Embed a database's glossary (re-embeds if the file changed). Returns the entry count."""
    entries = glossary_entries(db_id)
    collection = get_collection(COLLECTION_NAME)
    existing = collection.get(where={"db_id": db_id})
    documents = [_document(e) for e in entries]
    current = sorted(zip(existing["documents"] or [], [m.get("definition") for m in existing["metadatas"] or []]))
    if current != sorted(zip(documents, [e["definition"] for e in entries])):
        _rebuild()
    return len(entries)


def _rebuild() -> None:
    """Drop the collection and embed every glossary file again (a few dozen entries: instant).

    Why not delete just the changed entries? We tried: on Chroma 1.5 deleting
    items from a tiny HNSW index left it unreadable after a reload ("Error
    creating hnsw segment reader: Nothing found on disk"). Rebuilding is simpler
    and the glossary is small, so it costs nothing."""
    from app.rag.chroma import get_client
    get_client().delete_collection(COLLECTION_NAME)
    get_collection.cache_clear()
    collection = get_collection(COLLECTION_NAME)
    for path in sorted(CURATED_DIR.glob("*_glossary.json")):
        db_id = path.name.removesuffix("_glossary.json")
        entries = glossary_entries(db_id)
        if entries:
            collection.add(ids=[f"{db_id}::{i}" for i in range(len(entries))],
                           documents=[_document(e) for e in entries],
                           metadatas=[{"db_id": db_id, "term": e["term"], "definition": e["definition"]}
                                      for e in entries])
            logger.info("Indexed glossary", extra={"db_id": db_id, "entries": len(entries)})


def retrieve_glossary(question: str, db_id: str) -> list[tuple[str, float]]:
    """("term: definition", distance) for the relevant entries, closest first."""
    count = ensure_indexed(db_id)
    if not count:
        return []
    result = get_collection(COLLECTION_NAME).query(
        query_texts=[question], n_results=min(MAX_ENTRIES, count), where={"db_id": db_id})
    return [(_prompt_line(meta["term"], meta["definition"]), dist)
            for meta, dist in zip(result["metadatas"][0], result["distances"][0]) if dist <= MAX_DISTANCE]


def glossary_to_prompt(entries: list[tuple[str, float]]) -> str:
    if not entries:
        return ""
    return ("Business glossary (the company's agreed definitions; follow them instead of guessing):\n"
            + "\n".join(f"- {text}" for text, _ in entries))
