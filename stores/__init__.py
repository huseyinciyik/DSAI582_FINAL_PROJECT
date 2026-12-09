"""Vector-store backends behind one interface (see stores/base.py)."""
from stores.base import Chunk, VectorStore

BACKENDS = ("chroma", "qdrant", "lancedb")


def open_store(kb: str, backend: str, dim: int = 1024) -> VectorStore:
    # imports are local so a missing optional backend does not break the others
    if backend == "chroma":
        from stores.chroma_store import ChromaStore
        return ChromaStore(kb, dim)
    if backend == "qdrant":
        from stores.qdrant_store import QdrantStore
        return QdrantStore(kb, dim)
    if backend == "lancedb":
        from stores.lance_store import LanceStore
        return LanceStore(kb, dim)
    raise ValueError(f"unknown backend: {backend}")


__all__ = ["Chunk", "VectorStore", "BACKENDS", "open_store"]
