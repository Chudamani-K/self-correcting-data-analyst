"""Schema retrieval: find the tables most relevant to a question (Chroma).

One Chroma "document" per table. The text is the same compact description
the Writer sees (columns, keys, example values), so a question that mentions
"dog" can match a table whose PetType column has the example value 'dog'.
Each document carries metadata {"db_id": ..., "table": ...}.

Chroma is used for its built-in metadata filtering (`where={"db_id": ...}`, so
one collection serves every database) and persistence (data/chroma/).

Embeddings: Chroma's default local model (all-MiniLM-L6-v2, ONNX, ~80 MB,
downloaded once to ~/.cache/chroma): free and with no API rate limit.

Indexing is lazy: the first time a db_id is queried, its tables are embedded.
"""

import logging

import chromadb

from app.rag.chroma import get_collection
from app.schemas import TableInfo

logger = logging.getLogger(__name__)

COLLECTION_NAME = "schema_tables"


def _collection() -> chromadb.Collection:
    return get_collection(COLLECTION_NAME)


def ensure_indexed(db_id: str, tables: tuple[TableInfo, ...]) -> None:
    """Embed a database's tables if they aren't in the index yet."""
    collection = _collection()
    if collection.get(where={"db_id": db_id}, limit=1)["ids"]:
        return  # already indexed
    collection.add(
        ids=[f"{db_id}::{t.name}" for t in tables],
        documents=[t.to_prompt_text() for t in tables],
        metadatas=[{"db_id": db_id, "table": t.name} for t in tables],
    )
    logger.info("Indexed schema", extra={"db_id": db_id, "tables": len(tables)})


def retrieve_tables(question: str, db_id: str, tables: tuple[TableInfo, ...], k: int) -> list[str]:
    """Names of the k tables whose descriptions are most similar to the question."""
    ensure_indexed(db_id, tables)
    result = _collection().query(
        query_texts=[question],
        n_results=min(k, len(tables)),
        where={"db_id": db_id},  # the metadata filter: only this database
    )
    return [meta["table"] for meta in result["metadatas"][0]]
