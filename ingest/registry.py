"""The knowledge-base registry: kbs/registry.json.

For every KB it stores the display name, backend, list of documents, chunk
count, the LLM-written description and (optionally) a hand-written one. The
agent builds its retrieval tools from this file.
"""
from __future__ import annotations

import json

from config import KB_DIR

REGISTRY_PATH = KB_DIR / "registry.json"
MANUAL_PATH = KB_DIR / "manual_descriptions.json"   # hand-written, for the ablation


def load_manual_descriptions() -> dict:
    if MANUAL_PATH.exists():
        return json.loads(MANUAL_PATH.read_text(encoding="utf-8"))
    return {}


def load_registry() -> dict:
    if REGISTRY_PATH.exists():
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    return {}


def save_registry(reg: dict) -> None:
    KB_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(json.dumps(reg, ensure_ascii=False, indent=2), encoding="utf-8")


def update_kb(kb: str, **fields) -> dict:
    reg = load_registry()
    reg.setdefault(kb, {}).update(fields)
    save_registry(reg)
    return reg[kb]


def description_text(kb: str, entry: dict, source: str = "auto") -> str:
    """Flatten a description into the text the router/agent reads.

    source="auto" uses the LLM-written description, "manual" the hand-written one
    from kbs/manual_descriptions.json (used in the ablation). Falls back to the
    auto one if no manual text exists (e.g. for KBs created in the builder).
    """
    if source == "manual":
        manual = load_manual_descriptions().get(kb)
        if manual:
            return manual
    d = entry.get("description") or {}
    parts = [d.get("summary", "")]
    if d.get("covers"):
        parts.append("Kapsadığı konular: " + "; ".join(d["covers"]))
    if d.get("not_covers"):
        parts.append("Kapsamadığı konular: " + "; ".join(d["not_covers"]))
    if d.get("example_questions"):
        parts.append("Örnek sorular: " + " | ".join(d["example_questions"]))
    return "\n".join(p for p in parts if p)
