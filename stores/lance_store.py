from __future__ import annotations

import lancedb

from config import VECTOR_DIR
from stores.base import Chunk, VectorStore

_db = None


def _get_db():
    global _db
    if _db is None:
        _db = lancedb.connect(str(VECTOR_DIR / "lancedb"))
    return _db


class LanceStore(VectorStore):
    backend = "lancedb"

    def __init__(self, kb: str, dim: int):
        super().__init__(kb, dim)
        self.db = _get_db()

    def _table(self):
        try:
            return self.db.open_table(self.kb)
        except Exception:
            return None

    def reset(self) -> None:
        try:
            self.db.drop_table(self.kb)
        except Exception:
            pass

    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        rows = [
            {"id": c.id, "kb": c.kb, "doc": c.doc, "title": c.title, "page": c.page, "text": c.text, "vector": v}
            for c, v in zip(chunks, vectors)
        ]
        table = self._table()
        if table is None:
            self.db.create_table(self.kb, data=rows)
        else:
            table.add(rows)

    def search(self, vector: list[float], k: int) -> list[Chunk]:
        table = self._table()
        if table is None:
            return []
        rows = table.search(vector).distance_type("cosine").limit(k).to_list()
        return [
            Chunk(
                id=r["id"], kb=r["kb"], doc=r["doc"], title=r["title"], page=r["page"],
                text=r["text"], score=1.0 - r["_distance"],
            )
            for r in rows
        ]

    def count(self) -> int:
        table = self._table()
        return 0 if table is None else table.count_rows()
