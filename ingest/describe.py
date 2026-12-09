"""Let the LLM write a knowledge-base (tool) description from a sample of chunks.

Non-technical users cannot be expected to write a good tool description, so
after indexing we show the LLM a sample of the collection and ask it what the
collection covers, what it does not cover, and which questions it can answer.
"""
from __future__ import annotations

import json
import random

from llm import get_llm
from stores.base import Chunk

PROMPT = """Bir bankada çalışan bir yapay zekâ asistanı, soruları cevaplamak için birden fazla bilgi tabanı arasında seçim yapacak. Aşağıda "{name}" adlı bir bilgi tabanındaki doküman başlıkları ve rastgele seçilmiş metin parçaları var.

Bu bilgi tabanını, asistanın doğru seçim yapabileceği şekilde tanımla. Sadece aşağıdaki alanları içeren geçerli bir JSON döndür:
{{
  "summary": "Bilgi tabanının 2-3 cümlelik Türkçe özeti: hangi tür dokümanlar var, kimin için",
  "covers": ["kapsadığı somut konu 1", "konu 2", "... (5-8 madde)"],
  "not_covers": ["karıştırılabilecek ama bu bilgi tabanında OLMAYAN konu 1", "... (2-4 madde)"],
  "example_questions": ["bu bilgi tabanından cevaplanabilecek gerçekçi soru 1", "... (3-5 soru)"]
}}

Doküman başlıkları:
{titles}

Metin parçaları:
{samples}
"""


def describe_kb(name: str, chunks: list[Chunk], n_samples: int = 14, seed: int = 0) -> dict:
    rng = random.Random(seed)
    # spread the sample over documents so that small documents are also seen
    by_doc: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_doc.setdefault(c.doc, []).append(c)
    sample: list[Chunk] = []
    docs = list(by_doc.values())
    while len(sample) < n_samples and any(docs):
        for group in docs:
            if group and len(sample) < n_samples:
                sample.append(group.pop(rng.randrange(len(group))))
    titles = sorted({c.title for c in chunks})
    samples = "\n\n".join(f"[{c.title}]\n{c.text[:600]}" for c in sample)

    llm = get_llm(json_mode=True)
    msg = PROMPT.format(name=name, titles="\n".join(f"- {t}" for t in titles), samples=samples)
    for _ in range(3):
        try:
            data = json.loads(llm.invoke(msg).content)
            if isinstance(data, dict) and data.get("summary"):
                return {
                    "summary": data.get("summary", ""),
                    "covers": list(data.get("covers", [])),
                    "not_covers": list(data.get("not_covers", [])),
                    "example_questions": list(data.get("example_questions", [])),
                }
        except (json.JSONDecodeError, AttributeError):
            continue
    raise RuntimeError(f"could not get a description for {name}")
