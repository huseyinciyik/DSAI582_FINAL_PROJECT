from __future__ import annotations

import atexit
import uuid

from qdrant_client import QdrantClient
from qdrant_client import models as qm

from config import VECTOR_DIR
from stores.base import Chunk, VectorStore

_client = None


def _get_client():
    # Qdrant "local mode" (no server). It locks its folder, so keep one client per process.
    global _client
    if _client is None:
        _client = QdrantClient(path=str(VECTOR_DIR / "qdrant"))
        atexit.register(_client.close)  # close cleanly before interpreter shutdown
    return _client


def _point_id(chunk_id: str) -> str:
    # Qdrant ids must be ints or UUIDs; derive a stable UUID from our chunk id
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantStore(VectorStore):
    backend = "qdrant"

    def __init__(self, kb: str, dim: int):
        super().__init__(kb, dim)
        self.client = _get_client()
        if not self.client.collection_exists(self.kb):
            self._create()

    def _create(self):
        self.client.create_collection(
            self.kb, vectors_config=qm.VectorParams(size=self.dim, distance=qm.Distance.COSINE)
        )

    def reset(self) -> None:
        if self.client.collection_exists(self.kb):
            self.client.delete_collection(self.kb)
        self._create()

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        points = [
            qm.PointStruct(
                id=_point_id(c.id),
                vector=v,
                payload={"id": c.id, "kb": c.kb, "doc": c.doc, "title": c.title, "page": c.page, "text": c.text},
            )
            for c, v in zip(chunks, vectors)
        ]
        for i in range(0, len(points), 256):
            self.client.upsert(self.kb, points=points[i : i + 256])

    def search(self, vector: list[float], k: int) -> list[Chunk]:
        res = self.client.query_points(self.kb, query=vector, limit=k, with_payload=True)
        return [Chunk(score=p.score, **p.payload) for p in res.points]

    def count(self) -> int:
        return self.client.count(self.kb).count
