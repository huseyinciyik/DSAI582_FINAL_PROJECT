"""Project-wide settings. Every system (agent and baselines) reads the same values."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
KB_DIR = ROOT / "kbs"                 # registry + descriptions (committed)
CHUNK_DIR = KB_DIR / "chunks"         # chunk dumps for labelling (not committed)
VECTOR_DIR = ROOT / "vectordb"        # vector store files (not committed)

# Models (served by Ollama)
OLLAMA_HOST = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
LLM_MODEL = "qwen2.5:7b"
LLM_NUM_CTX = 8192

# Chunking
CHUNK_CHARS = 1000
CHUNK_OVERLAP_CHARS = 200

# Retrieval
TOP_K = 5

# Which backend hosts which knowledge base. In a bank each team may keep its
# data in a different vector database; the agent only sees the common interface.
DEFAULT_KBS = {
    "kb_bddk":       {"name": "BDDK Düzenlemeleri",          "backend": "chroma"},
    "kb_kvkk_masak": {"name": "KVKK ve MASAK",               "backend": "chroma"},
    "kb_urun_ucret": {"name": "Ürün ve Ücret Tarifeleri",    "backend": "qdrant"},
    "kb_tuketici":   {"name": "Tüketici Koruma ve Şikâyet",  "backend": "qdrant"},
    "kb_ik_etik":    {"name": "İK ve Etik İlkeler",          "backend": "lancedb"},
    "kb_operasyon":  {"name": "Operasyon Prosedürleri",      "backend": "lancedb"},
}
