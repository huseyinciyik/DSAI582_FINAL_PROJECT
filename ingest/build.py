"""Build (or rebuild) knowledge bases: parse -> chunk -> embed -> store -> describe.

    python -m ingest.build                 # all default KBs
    python -m ingest.build kb_bddk         # one KB
    python -m ingest.build --no-describe   # skip the LLM description step

The same `build_kb` function is used by the Streamlit builder for user-created KBs.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from config import CHUNK_DIR, DATA_DIR, DEFAULT_KBS
from ingest.chunk import chunk_pages
from ingest.describe import describe_kb
from ingest.embed import chunk_embedding_text, embed_texts
from ingest.parse import SUPPORTED, guess_title, parse_file
from ingest.registry import update_kb
from stores import Chunk, open_store


def _source_titles() -> dict[str, str]:
    path = DATA_DIR / "sources.json"
    if not path.exists():
        return {}
    titles = {}
    for docs in json.loads(path.read_text(encoding="utf-8")).values():
        for d in docs:
            titles[d["file"]] = d["title"]
    return titles


def load_chunks(kb: str) -> list[Chunk]:
    path = CHUNK_DIR / f"{kb}.jsonl"
    with path.open(encoding="utf-8") as f:
        return [Chunk.from_dict(json.loads(line)) for line in f]


def build_kb(kb: str, name: str, backend: str, folder: Path,
             describe: bool = True, log=print) -> dict:
    t0 = time.time()
    titles = _source_titles()
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED)
    if not files:
        raise ValueError(f"no supported documents in {folder}")

    chunks: list[Chunk] = []
    for path in files:
        pages = parse_file(path)
        title = titles.get(path.name) or guess_title(path, pages)
        doc_chunks = chunk_pages(pages, kb=kb, doc=path.name, title=title)
        log(f"  {path.name}: {len(pages)} page(s), {len(doc_chunks)} chunks")
        chunks.extend(doc_chunks)

    CHUNK_DIR.mkdir(parents=True, exist_ok=True)
    with (CHUNK_DIR / f"{kb}.jsonl").open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

    log(f"  embedding {len(chunks)} chunks ...")
    vectors = embed_texts([chunk_embedding_text(c.title, c.text) for c in chunks])

    store = open_store(kb, backend, dim=len(vectors[0]))
    store.reset()
    store.add(chunks, vectors)
    log(f"  stored in {backend}: {store.count()} vectors")

    entry = update_kb(
        kb, name=name, backend=backend, folder=str(folder.relative_to(folder.parents[1])),
        docs=[{"file": p.name, "title": titles.get(p.name) or p.stem} for p in files],
        n_chunks=len(chunks),
    )
    if describe:
        log("  writing description with the LLM ...")
        entry = update_kb(kb, description=describe_kb(name, chunks))
    log(f"  done in {time.time() - t0:.0f}s")
    return entry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kbs", nargs="*", help="KB ids (default: all)")
    ap.add_argument("--no-describe", action="store_true")
    args = ap.parse_args()
    for kb in args.kbs or list(DEFAULT_KBS):
        cfg = DEFAULT_KBS[kb]
        print(f"[{kb}] {cfg['name']} -> {cfg['backend']}")
        build_kb(kb, cfg["name"], cfg["backend"], DATA_DIR / kb, describe=not args.no_describe)


if __name__ == "__main__":
    main()
