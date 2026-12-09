"""Turn an uploaded file into a list of (page_number, text) pairs."""
from __future__ import annotations

import re
from pathlib import Path

import pdfplumber
from docx import Document

SUPPORTED = {".pdf", ".docx", ".md", ".txt"}


def _clean(text: str) -> str:
    text = text.replace("­", "")                 # soft hyphen
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # words split across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _cell(text) -> str:
    return " ".join(str(text or "").split())


def _pdf_page_text(page) -> str:
    """Plain text outside tables + one line per table row ("cell | cell | ...").

    Reading tables row by row keeps a fee name next to its amount; plain text
    extraction interleaves the lines of neighbouring cells. Rotated (non-upright)
    characters, e.g. vertical side labels, are dropped because they get mixed
    into the horizontal text.
    """
    page = page.filter(lambda o: o.get("object_type") != "char" or o.get("upright", True))
    tables = page.find_tables()
    if not tables:
        return page.extract_text() or ""

    def outside(obj):
        x0, top, x1, bottom = obj.get("x0", 0), obj.get("top", 0), obj.get("x1", 0), obj.get("bottom", 0)
        for t in tables:
            tx0, ttop, tx1, tbottom = t.bbox
            if x0 >= tx0 - 1 and x1 <= tx1 + 1 and top >= ttop - 1 and bottom <= tbottom + 1:
                return False
        return True

    parts = [page.filter(outside).extract_text() or ""]
    for t in tables:
        for row in t.extract():
            cells = [_cell(c) for c in row]
            cells = [c for c in cells if c and c != "-"]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def parse_file(path: Path) -> list[tuple[int, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        pages = []
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = _clean(_pdf_page_text(page))
                if text:
                    pages.append((i, text))
        return pages
    if suffix == ".docx":
        doc = Document(str(path))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        return [(0, _clean("\n".join(parts)))]
    if suffix in {".md", ".txt"}:
        return [(0, _clean(path.read_text(encoding="utf-8")))]
    raise ValueError(f"unsupported file type: {suffix}")


def guess_title(path: Path, pages: list[tuple[int, str]]) -> str:
    """Markdown: first heading. Otherwise the file name in readable form."""
    if path.suffix.lower() == ".md" and pages:
        for line in pages[0][1].splitlines():
            if line.startswith("# "):
                return line[2:].strip()
    return path.stem.replace("_", " ")
