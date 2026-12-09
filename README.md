# Agentic Multi-Source RAG for Non-Technical Bank Teams

DSAI 582 – Agentic AI, Final Project

A no-code builder that lets non-technical teams create their own knowledge bases from PDF/Word files, and an agent that answers questions across all of them. The agent treats every knowledge base as a separate retrieval tool, plans which ones to query, grades the evidence it retrieves, rewrites the query when evidence is weak (max. 3 iterations), cites its sources, and declines with a clarifying question when no answer can be found.

## Components

- **Builder** – upload documents → parse → chunk → embed (BGE-M3) → vector store. An LLM writes the knowledge-base (tool) description automatically.
- **Agent** – LangGraph: plan → retrieve → grade → rewrite / answer / refuse, with conversation memory and a visible source trace.
- **Evaluation** – Turkish question set (single-source, multi-source, unanswerable); baselines: no retrieval, single merged index, embedding router; ablations: auto vs. manual tool descriptions, with vs. without the grading/rewriting loop.
- **UI** – Streamlit.

## Knowledge bases (public Turkish banking documents)

| Folder | Content |
|---|---|
| `data/kb_bddk` | BDDK regulations |
| `data/kb_kvkk_masak` | KVKK and MASAK guidance |
| `data/kb_urun_ucret` | Product terms and fee schedules (retail and corporate) |
| `data/kb_tuketici` | Consumer protection / banking complaints |
| `data/kb_ik_etik` | HR and code-of-conduct policies |
| `data/kb_operasyon` | Operational procedures |

## Setup

Requirements: Python 3.11+ and [Ollama](https://ollama.com).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
ollama pull bge-m3        # multilingual embedding model
ollama pull qwen2.5:7b    # LLM used by all systems
```

## Getting the data

The public source documents are not stored in this repository. Their URLs are listed in `data/sources.json`; download them with:

```bash
python scripts/download_data.py
```

This fetches 21 PDFs (~10 MB) into the `data/kb_*` folders. The operational procedures in `data/kb_operasyon/` are synthetic documents written for this project for a fictional bank ("Örnek Bank A.Ş."); they are stored in the repository.

## Building the knowledge bases

```bash
python -m ingest.build            # all six KBs (~8 min on a laptop)
python -m ingest.build kb_bddk    # a single KB
```

Each KB is parsed (tables are read row by row), split into ~1000-character chunks with 200 characters of overlap (new chunk at each legal article), embedded with BGE-M3 and stored in its backend. The LLM then writes the KB description that the agent uses as the tool description; it is saved in `kbs/registry.json`. Hand-written descriptions for the ablation are in `kbs/manual_descriptions.json`.

| KB | Backend | Chunks |
|---|---|---|
| kb_bddk | Chroma | 597 |
| kb_kvkk_masak | Chroma | 239 |
| kb_urun_ucret | Qdrant | 169 |
| kb_tuketici | Qdrant | 275 |
| kb_ik_etik | LanceDB | 97 |
| kb_operasyon | LanceDB | 24 |

## Repository layout

```
data/     source documents, one folder per knowledge base (+ sources.json)
scripts/  data download script
ingest/   parsing, chunking, embedding, auto tool descriptions
stores/   common vector-store interface and backend adapters (Chroma, Qdrant, LanceDB)
kbs/      KB registry, auto and manual descriptions
agent/    LangGraph agent
eval/     test set, baselines, metrics
app/      Streamlit interface
report/   IEEE-format article
```

## Status

Work in progress.
