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

## Repository layout

```
data/     source documents, one folder per knowledge base
ingest/   parsing, chunking, embedding, auto tool descriptions
stores/   common vector-store interface and backend adapters
agent/    LangGraph agent
eval/     test set, baselines, metrics
app/      Streamlit interface
report/   IEEE-format article
```

## Status

Work in progress.
