"""Common interface that every vector-store backend implements."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field


@dataclass
class Chunk:
    id: str            # stable id: "<kb>::<doc file>::<index>"
    kb: str
    doc: str           # file name
    title: str         # human-readable document title
    page: int          # 1-based page (0 for non-paged formats)
    text: str
    score: float = 0.0 # filled in by search
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


class VectorStore(ABC):
    """One knowledge base stored in one backend."""

    backend: str = "base"

    def __init__(self, kb: str, dim: int):
        self.kb = kb
        self.dim = dim

    @abstractmethod
    def reset(self) -> None:
        """Delete and recreate the collection."""

    @abstractmethod
    def add(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        ...

    @abstractmethod
    def search(self, vector: list[float], k: int) -> list[Chunk]:
        """Return the k most similar chunks, best first, with `score` = cosine similarity."""

    @abstractmethod
    def count(self) -> int:
        ...
