"""Split parsed pages into overlapping chunks.

Lines are packed into chunks of about CHUNK_CHARS characters. A new chunk is
started at an article heading ("MADDE 12", "Madde 3 —") when the current chunk
is already reasonably long, so that legal articles are not cut in the middle
more than necessary. The last lines of a chunk are repeated at the start of the
next one (overlap).
"""
from __future__ import annotations

import re

from config import CHUNK_CHARS, CHUNK_OVERLAP_CHARS
from stores.base import Chunk

ARTICLE = re.compile(r"^\s*(MADDE|Madde)\s+\d+|^#{1,3}\s")


def chunk_pages(pages: list[tuple[int, str]], kb: str, doc: str, title: str,
                size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[Chunk]:
    lines: list[tuple[int, str]] = []
    for page_no, text in pages:
        for line in text.splitlines():
            line = line.strip()
            if line:
                lines.append((page_no, line))

    chunks: list[Chunk] = []
    current: list[tuple[int, str]] = []
    length = 0

    def emit():
        if not current:
            return
        text = "\n".join(l for _, l in current)
        chunks.append(Chunk(id=f"{kb}::{doc}::{len(chunks)}", kb=kb, doc=doc,
                            title=title, page=current[0][0], text=text))

    for page_no, line in lines:
        starts_article = bool(ARTICLE.match(line))
        too_long = length + len(line) > size
        if current and (too_long or (starts_article and length > size * 0.4)):
            emit()
            if starts_article:
                current, length = [], 0        # articles start clean, no overlap
            else:
                keep, kept_len = [], 0
                for item in reversed(current):  # carry the tail over as overlap
                    if kept_len + len(item[1]) > overlap:
                        break
                    keep.insert(0, item)
                    kept_len += len(item[1])
                current, length = keep, kept_len
        current.append((page_no, line))
        length += len(line) + 1
    emit()
    return chunks
