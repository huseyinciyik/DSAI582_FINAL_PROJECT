from __future__ import annotations

import chromadb

from config import VECTOR_DIR
from stores.base import Chunk, VectorStore

_client = None


def _get_client():
    # one client per process; Chroma keeps the files under vectordb/chroma
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(VECTOR_DIR / "chroma"))
    return _client


class ChromaStore(VectorStore):
    backend = "chroma"

    def __init__(self, kb: str, dim: int):
        super().__init__(kb, dim)
        self.client = _get_client()
        self.col = self._open()

    def _open(self):
        return self.client.get_or_create_collection(
            name=self.kb, configuration={"hnsw": {"space": "cosine"}}
        )

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.kb)
        except Exception:
            pass
        self.col = self._open()

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        for i in range(0, len(chunks), 500):
            part = chunks[i : i + 500]
            self.col.add(
                ids=[c.id for c in part],
                embeddings=vectors[i : i + 500],
                documents=[c.text for c in part],
                metadatas=[{"kb": c.kb, "doc": c.doc, "title": c.title, "page": c.page} for c in part],
            )

    def search(self, vector: list[float], k: int) -> list[Chunk]:
        res = self.col.query(query_embeddings=[vector], n_results=k)
        out = []
        for cid, text, meta, dist in zip(
            res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
        ):
            out.append(Chunk(id=cid, text=text, score=1.0 - dist, **meta))
        return out

    def count(self) -> int:
        return self.col.count()
