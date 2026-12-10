"""Merge the reviewed question files into eval/testset.jsonl and a CSV for manual review.

Inputs (all reviewed by a human):
  eval/single_source.json   LLM-drafted (eval/generate_testset.py), filtered and corrected by hand
  eval/multi_source.json    written by hand, needs two KBs
  eval/unanswerable.json    written by hand, no KB contains the answer

gold_chunks is a list of groups, one group per piece of evidence the answer needs; a group is
satisfied if ANY of its chunk ids is retrieved (some facts appear in more than one chunk).

    python -m eval.build_testset
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from config import CHUNK_DIR, DEFAULT_KBS

EVAL_DIR = Path(__file__).parent
SOURCES = [("single", "single_source.json"), ("multi", "multi_source.json"),
           ("unanswerable", "unanswerable.json")]
OUT_JSONL = EVAL_DIR / "testset.jsonl"
OUT_CSV = EVAL_DIR / "testset_review.csv"


def _known_chunk_ids() -> set[str]:
    ids = set()
    for kb in DEFAULT_KBS:
        with (CHUNK_DIR / f"{kb}.jsonl").open(encoding="utf-8") as f:
            ids.update(json.loads(line)["id"] for line in f)
    return ids


def _normalise_groups(gold) -> list[list[str]]:
    return [[g] if isinstance(g, str) else list(g) for g in gold]


def build() -> list[dict]:
    known = _known_chunk_ids()
    items = []
    for qtype, name in SOURCES:
        for raw in json.loads((EVAL_DIR / name).read_text(encoding="utf-8")):
            item = {
                "id": f"Q{len(items) + 1:03d}",
                "type": qtype,
                "question": raw["question"].strip(),
                "answer": raw.get("answer", "").strip(),
                "gold_kbs": raw.get("gold_kbs", []),
                "gold_chunks": _normalise_groups(raw.get("gold_chunks", [])),
            }
            if "note" in raw:
                item["note"] = raw["note"]
            _check(item, known)
            items.append(item)
    return items


def _check(item: dict, known: set[str]) -> None:
    qid, t = item["id"], item["type"]
    expected_kbs = {"single": 1, "multi": 2, "unanswerable": 0}[t]
    assert len(item["gold_kbs"]) == expected_kbs, f"{qid}: {t} needs {expected_kbs} gold KBs"
    assert all(kb in DEFAULT_KBS for kb in item["gold_kbs"]), f"{qid}: unknown KB"
    if t != "unanswerable":
        assert item["answer"], f"{qid}: missing reference answer"
        assert len(item["gold_chunks"]) >= expected_kbs, f"{qid}: missing gold chunks"
    for group in item["gold_chunks"]:
        for cid in group:
            assert cid in known, f"{qid}: unknown chunk id {cid}"
            assert cid.split("::")[0] in item["gold_kbs"], f"{qid}: chunk {cid} outside gold KBs"


def main() -> None:
    items = build()
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:  # utf-8-sig so Excel shows Turkish chars
        w = csv.writer(f)
        w.writerow(["id", "type", "gold_kbs", "question", "reference_answer", "gold_chunks", "ok?", "comment"])
        for it in items:
            w.writerow([it["id"], it["type"], " + ".join(it["gold_kbs"]), it["question"], it["answer"],
                        " ; ".join(" | ".join(g) for g in it["gold_chunks"]), "", ""])
    by_type = Counter(it["type"] for it in items)
    by_kb = Counter(kb for it in items for kb in it["gold_kbs"])
    print(f"{len(items)} questions -> {OUT_JSONL.name}, {OUT_CSV.name}")
    print("by type:", dict(by_type))
    print("KB mentions:", dict(by_kb))


if __name__ == "__main__":
    main()
