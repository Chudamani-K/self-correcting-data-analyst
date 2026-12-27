"""One Chroma client for the whole app, and a helper to open a collection.

All three retrieval components (schema tables, few-shot examples, glossary)
live in the same persistent Chroma folder (data/chroma/), each in its own
collection, all embedded with Chroma's default local model (all-MiniLM-L6-v2).
See README.md for why Chroma and not FAISS.
"""

from functools import lru_cache

import chromadb

from app.config import get_settings


@lru_cache(maxsize=1)
def get_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(get_settings().chroma_dir))


@lru_cache(maxsize=8)
def get_collection(name: str) -> chromadb.Collection:
    # Cosine distance: 0 = same meaning.
    return get_client().get_or_create_collection(name, configuration={"hnsw": {"space": "cosine"}})
