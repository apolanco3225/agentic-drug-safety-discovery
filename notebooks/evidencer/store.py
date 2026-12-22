"""The Chroma vector store: open it, query it, grow it."""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Sequence

from chromadb import PersistentClient
from chromadb.api.models.Collection import Collection

from .config import load_settings
from .documents import Doc
from .llm import active_backend, embed

#: Metadata `source` values. Seed records ship with the project; live ones are fetched.
SOURCE_SEED = "seed"
SOURCE_LIVE = "live"


def active_collection_name() -> str:
    """The collection in use: the active backend's, else the one in `config.yaml`."""
    backend = active_backend()
    return getattr(backend, "collection", None) or load_settings().collection


def get_collection(path: str | None = None, collection: str | None = None) -> Collection:
    """Open (or create) the collection. Cached, so one process keeps one handle."""
    return _open(str(path or load_settings().chroma_path), collection or active_collection_name())


@lru_cache(maxsize=None)
def _open(path: str, collection: str) -> Collection:
    client = PersistentClient(path=path)
    try:
        return client.get_collection(collection)
    except Exception:
        # New collections are cosine, like the seed store: `similarity()` relies on it.
        return client.create_collection(
            collection, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )


def query(text: str, k: int) -> List[Doc]:
    """Embed `text` and return the k nearest docs, nearest first."""
    col = get_collection()
    res = col.query(
        query_embeddings=embed([text]),
        n_results=k,
        include=["distances", "metadatas", "documents"],
    )
    return [
        {
            "id": res["ids"][0][i],
            "distance": res["distances"][0][i],     # cosine distance, lower is better
            "metadata": res["metadatas"][0][i],
            "text": res["documents"][0][i],
        }
        for i in range(len(res["ids"][0]))
    ]


def upsert(ids: Sequence[str], texts: Sequence[str], metadatas: Sequence[Dict[str, Any]]) -> int:
    """Embed and upsert records; returns how many were written."""
    if not ids:
        return 0
    get_collection().upsert(
        ids=list(ids), embeddings=embed(texts), documents=list(texts), metadatas=list(metadatas)
    )
    return len(ids)


def count() -> int:
    return get_collection().count()


def reset_to_seed() -> int:
    """Drop every live-fetched record, leaving the seed store. Returns the new count.

    The live upsert is permanent, so a demo that wants to show the confidence gate
    firing has to undo earlier fallback runs first.
    """
    get_collection().delete(where={"source": SOURCE_LIVE})
    return count()
