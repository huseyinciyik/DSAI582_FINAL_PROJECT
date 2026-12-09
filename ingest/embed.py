"""Embeddings via Ollama (bge-m3). Shared by indexing, the agent and the baselines."""
from __future__ import annotations

from functools import lru_cache

import ollama

from config import EMBED_MODEL, OLLAMA_HOST


@lru_cache(maxsize=1)
def _client() -> ollama.Client:
    return ollama.Client(host=OLLAMA_HOST)


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    vectors: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        res = _client().embed(model=EMBED_MODEL, input=texts[i : i + batch_size])
        vectors.extend(res["embeddings"])
    return vectors


@lru_cache(maxsize=2048)
def _embed_query_cached(text: str) -> tuple[float, ...]:
    return tuple(embed_texts([text])[0])


def embed_query(text: str) -> list[float]:
    return list(_embed_query_cached(text))


def chunk_embedding_text(title: str, text: str) -> str:
    # The document title is embedded together with the chunk so that, e.g., a
    # retail fee table and a corporate fee table remain distinguishable.
    return f"{title}\n{text}"
