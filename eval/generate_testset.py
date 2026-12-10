"""Draft the answerable part of the test set with an LLM; a human reviews every item afterwards.

Single-source items: sample a content-rich chunk from one KB and ask the model for a question that
the chunk alone answers. Two-source items: take a chunk from KB A, find its nearest neighbour in
KB B (so the pair is about the same topic) and ask for one question that needs both.

The drafts are written with qwen2.5:14b, a different (larger) model than the 7B agent, so the agent
is not graded on questions phrased by itself. Unanswerable questions are written by hand
(eval/unanswerable.json) and merged in by eval/build_testset.py.

    python -m eval.generate_testset            # -> eval/drafts.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from config import DEFAULT_KBS
from ingest.build import load_chunks
from llm import get_llm
from retrieval import search_kb
from stores import Chunk

GEN_MODEL = "qwen2.5:14b"
OUT = Path(__file__).parent / "drafts.jsonl"

SINGLE_PER_KB = {"kb_bddk": 6, "kb_kvkk_masak": 6, "kb_urun_ucret": 6,
                 "kb_tuketici": 6, "kb_ik_etik": 6, "kb_operasyon": 6}
CANDIDATES_PER_KB = 2  # draft 2x as many as needed so the reviewer can drop weak ones

# Topic pairs where a real employee question plausibly spans both KBs.
PAIRS = [
    ("kb_urun_ucret", "kb_tuketici"), ("kb_tuketici", "kb_urun_ucret"),
    ("kb_operasyon", "kb_kvkk_masak"), ("kb_kvkk_masak", "kb_operasyon"),
    ("kb_operasyon", "kb_tuketici"), ("kb_bddk", "kb_kvkk_masak"),
    ("kb_ik_etik", "kb_kvkk_masak"), ("kb_ik_etik", "kb_bddk"),
    ("kb_bddk", "kb_tuketici"), ("kb_operasyon", "kb_bddk"),
    ("kb_urun_ucret", "kb_operasyon"),
]
PAIR_CANDIDATES = 5  # per (A, B) direction

SINGLE_PROMPT = """Bir bankada çalışan, teknik olmayan bir personelin iş sırasında sorabileceği TEK bir soru yaz.
Soru YALNIZCA aşağıdaki metindeki bilgiyle cevaplanabilmeli ve somut bir bilgi (süre, tutar, oran,
koşul, yükümlülük, tanım vb.) sormalı.

Kurallar:
- Soruda doküman adını, madde numarasını veya "bu metne göre" gibi ifadeleri KULLANMA.
- Soru Türkçe, doğal ve tek cümle olsun.
- Cevap kısa olsun (en fazla 2 cümle) ve metinden doğrudan çıksın.
- Metin soru üretmeye uygun değilse (içindekiler, boş tablo, tanım listesi parçası vb.) "skip": true döndür.

Metin ({title}):
\"\"\"{text}\"\"\"

Sadece JSON döndür: {{"question": "...", "answer": "...", "skip": false}}"""

PAIR_PROMPT = """Bir bankada çalışan personelin sorabileceği TEK bir soru yaz. Sorunun tam cevabı İKİ metnin
BİRLİKTE kullanılmasını gerektirmeli: soru, A metninden bir bilgi ve B metninden başka bir bilgi istemeli
(ör. "X ne kadar ve müşteri buna nasıl itiraz edebilir?"). Yalnızca bir metinle cevaplanabiliyorsa olmaz.

Kurallar:
- Doküman adı, madde numarası veya "metne göre" gibi ifadeler KULLANMA.
- Soru Türkçe, doğal, en fazla iki cümle.
- Cevap kısa olsun ve her iki metinden aldığı bilgiyi içersin.
- İki metin arasında anlamlı bir soru kurulamıyorsa "skip": true döndür.

A metni ({title_a}):
\"\"\"{text_a}\"\"\"

B metni ({title_b}):
\"\"\"{text_b}\"\"\"

Sadece JSON döndür: {{"question": "...", "answer_a": "...", "answer_b": "...", "skip": false}}"""


def _is_content_rich(c: Chunk) -> bool:
    text = c.text
    if len(text) < 450:
        return False
    # skip tables of contents and index pages
    if text.count("....") > 3 or len(re.findall(r"\bMADDE\s+\d+", text)) > 4:
        return False
    letters = sum(ch.isalpha() for ch in text)
    return letters / len(text) > 0.6


def _ask(llm, prompt: str) -> dict | None:
    for _ in range(3):
        try:
            data = json.loads(llm.invoke(prompt).content)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, dict):
            return data
    return None


def draft_single(llm, rng: random.Random, log=print) -> list[dict]:
    out = []
    for kb, n in SINGLE_PER_KB.items():
        pool = [c for c in load_chunks(kb) if _is_content_rich(c)]
        rng.shuffle(pool)
        # spread over documents: round-robin by doc
        by_doc: dict[str, list[Chunk]] = {}
        for c in pool:
            by_doc.setdefault(c.doc, []).append(c)
        order = [c for group in zip(*by_doc.values()) for c in group] if len(by_doc) > 1 else pool
        order += [c for c in pool if c not in order]
        made = 0
        for c in order:
            if made >= n * CANDIDATES_PER_KB:
                break
            data = _ask(llm, SINGLE_PROMPT.format(title=c.title, text=c.text))
            if not data or data.get("skip") or not data.get("question"):
                continue
            out.append({"type": "single", "question": data["question"].strip(),
                        "answer": str(data.get("answer", "")).strip(),
                        "gold_kbs": [kb], "gold_chunks": [c.id]})
            made += 1
            log(f"[single] {kb} {made}: {data['question']}")
    return out


def draft_pairs(llm, rng: random.Random, log=print) -> list[dict]:
    out = []
    for kb_a, kb_b in PAIRS:
        pool = [c for c in load_chunks(kb_a) if _is_content_rich(c)]
        rng.shuffle(pool)
        made = 0
        for a in pool:
            if made >= PAIR_CANDIDATES:
                break
            hits = search_kb(kb_b, a.text[:1500], k=1)
            if not hits or hits[0].score < 0.55:
                continue  # nothing on the same topic in KB B
            b = hits[0]
            data = _ask(llm, PAIR_PROMPT.format(title_a=a.title, text_a=a.text,
                                                title_b=b.title, text_b=b.text))
            if not data or data.get("skip") or not data.get("question"):
                continue
            answer = f"{data.get('answer_a', '')} {data.get('answer_b', '')}".strip()
            out.append({"type": "multi", "question": data["question"].strip(), "answer": answer,
                        "gold_kbs": [kb_a, kb_b], "gold_chunks": [a.id, b.id],
                        "pair_score": round(b.score, 3)})
            made += 1
            log(f"[multi] {kb_a}+{kb_b} {made} ({b.score:.2f}): {data['question']}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--only", choices=["single", "multi"])
    args = ap.parse_args()

    rng = random.Random(args.seed)
    llm = get_llm(json_mode=True, temperature=0.3, model=GEN_MODEL)
    items = []
    if args.only != "multi":
        items += draft_single(llm, rng)
    if args.only != "single":
        items += draft_pairs(llm, rng)
    mode = "a" if args.only else "w"
    with OUT.open(mode, encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{len(items)} drafts -> {OUT}")


if __name__ == "__main__":
    assert set(SINGLE_PER_KB) == set(DEFAULT_KBS)
    main()
