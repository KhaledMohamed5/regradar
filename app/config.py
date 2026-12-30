"""Every setting in one place, each one overridable with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", ROOT / "data"))
PDF_DIR = DATA_DIR / "pdfs"
DOCS_FILE = DATA_DIR / "docs.json"
PAGES_FILE = DATA_DIR / "pages.jsonl.gz"

INDEX_DIR = DATA_DIR / "index"
CHUNKS_FILE = INDEX_DIR / "chunks.jsonl"
VECTORS_FILE = INDEX_DIR / "vectors.npy"
INDEX_META_FILE = INDEX_DIR / "meta.json"

# Ollama runs on your machine, not in the container by default.
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.getenv("RAG_EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "llama3.2")

# auto    = use Ollama when it answers, otherwise the offline fallback
# ollama  = force the local LLM, fail loudly when it is not running
# lexical = force the offline fallback
BACKEND = os.getenv("RAG_BACKEND", "auto").lower()

TOP_K = int(os.getenv("RAG_TOP_K", "4"))
CHUNK_CHARS = int(os.getenv("RAG_CHUNK_CHARS", "1100"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "160"))
