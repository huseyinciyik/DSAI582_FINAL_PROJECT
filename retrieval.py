"""Search a knowledge base by id, whatever backend it lives in."""
from __future__ import annotations

from functools import lru_cache

from config import TOP_K
from ingest.embed import embed_query
from ingest.registry import load_registry
from stores import Chunk, VectorStore, open_store


@lru_cache(maxsize=None)
def _store(kb: str, backend: str) -> VectorStore:
    return open_store(kb, backend)


def search_kb(kb: str, query: str, k: int = TOP_K) -> list[Chunk]:
    entry = load_registry()[kb]
    return _store(kb, entry["backend"]).search(embed_query(query), k)


def search_all(query: str, k: int = TOP_K, kbs: list[str] | None = None) -> list[Chunk]:
    """Search every KB and merge by score (used by the single-index style baseline)."""
    kbs = kbs or list(load_registry())
    hits = [c for kb in kbs for c in search_kb(kb, query, k)]
    return sorted(hits, key=lambda c: c.score, reverse=True)[:k]
