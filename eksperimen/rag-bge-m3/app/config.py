# Konfigurasi terpusat.

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _str(nama: str, default: str = "") -> str:
    return os.getenv(nama, default).strip()


def _int(nama: str, default: int) -> int:
    try:
        return int(os.getenv(nama, default))
    except ValueError:
        return default


def _float(nama: str, default: float) -> float:
    try:
        return float(os.getenv(nama, default))
    except ValueError:
        return default


def _bool(nama: str, default: bool) -> bool:
    nilai = os.getenv(nama)
    if nilai is None:
        return default
    return nilai.strip().lower() in {"1", "true", "yes", "y", "on"}


# Folder
DOC_DIR = Path(_str("DOC_DIR", str(BASE_DIR / "doc")))
STORAGE_DIR = Path(_str("STORAGE_DIR", str(BASE_DIR / "storage")))

# Model lokal (embedding & reranker, berjalan di server)
EMBED_NAME = _str("EMBED_NAME", "BAAI/bge-m3")
RERANK_NAME = _str("RERANK_NAME", "BAAI/bge-reranker-v2-m3")

# auto = float16 jika ada GPU, selain itu float32. "bfloat16" menghemat RAM ~50% di CPU (uji dulu kualitasnya).
TORCH_DTYPE = _str("TORCH_DTYPE", "auto").lower()

# Gemini (LLM)
GEMINI_API_KEY = _str("GEMINI_API_KEY")
GEMINI_MODEL = _str("GEMINI_MODEL", "gemini-3.6-flash")
GEMINI_MODEL_REWRITE = _str("GEMINI_MODEL_REWRITE", "gemini-3.5-flash-lite")

GEMINI_THINKING_LEVEL = _str("GEMINI_THINKING_LEVEL", "minimal").lower()
GEMINI_MAX_RETRY = _int("GEMINI_MAX_RETRY", 2)

# Chunking
MAX_CHARS_CHUNK = _int("MAX_CHARS_CHUNK", 1100)

# Retrieval
TOP_K_DENSE = _int("TOP_K_DENSE", 12)
TOP_K_BM25 = _int("TOP_K_BM25", 12)
TOP_K_KANDIDAT = _int("TOP_K_KANDIDAT", 20)
TOP_K_FINAL = _int("TOP_K_FINAL", 5)
RRF_K = _int("RRF_K", 60)
RERANK_MIN_SCORE = _float("RERANK_MIN_SCORE", 0.03)
RERANK_REL_SKOR = _float("RERANK_REL_SKOR", 0.10)

# Generasi
MAX_NEW_TOKENS = _int("MAX_NEW_TOKENS", 1200)
MAX_NEW_TOKENS_REWRITE = _int("MAX_NEW_TOKENS_REWRITE", 300)
MEMORY_TURNS = _int("MEMORY_TURNS", 3)
USE_QUERY_REWRITE = _bool("USE_QUERY_REWRITE", True)

# API
API_KEY = _str("API_KEY")
ALLOWED_ORIGINS = [o.strip() for o in _str("ALLOWED_ORIGINS").split(",") if o.strip()]
RATE_LIMIT_PER_MINUTE = _int("RATE_LIMIT_PER_MINUTE", 20)
MAX_MESSAGE_CHARS = _int("MAX_MESSAGE_CHARS", 1000)

# Database riwayat chat (Neon PostgreSQL)
DATABASE_URL = _str("DATABASE_URL")
