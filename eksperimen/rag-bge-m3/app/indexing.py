# Indeks pencarian: embedding (FAISS) + BM25 dengan stemming Bahasa Indonesia.

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from . import config
from .chunking import PENGETAHUAN_TAMBAHAN, daftar_pdf, muat_chunks

log = logging.getLogger(__name__)

CHUNKS_FILE = config.STORAGE_DIR / "chunks.json"
EMB_FILE = config.STORAGE_DIR / "embeddings.npy"
MANIFEST_FILE = config.STORAGE_DIR / "manifest.json"

# Tokenisasi untuk BM25
STOPWORDS_ID = set("""
yang dan di ke dari untuk pada dengan atau ini itu adalah ialah dalam akan oleh juga sebagai serta agar supaya
karena saat ketika jika apabila bila sudah telah belum masih para saya kami kita anda kamu dia mereka nya lah
kah pun bisa dapat harus perlu apa siapa kapan dimana mana bagaimana berapa mengapa kenapa yaitu yakni tersebut
tentang terhadap antara atas bawah sebelum sesudah setelah hingga sampai lalu kemudian tetapi namun hanya lebih sangat
""".split())

@lru_cache(maxsize=1)
def _stemmer():
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    return StemmerFactory().create_stemmer()

@lru_cache(maxsize=None)
def stem_kata(kata: str) -> str:
    return _stemmer().stem(kata)

def tokenisasi(teks: str):
    kata = re.findall(r"[a-z0-9]+", teks.lower())
    return [stem_kata(k) for k in kata if k not in STOPWORDS_ID and len(k) > 1]

# Build / cek indeks
def fingerprint() -> str:
    h = hashlib.sha256()
    for p in daftar_pdf():
        with open(p, "rb") as f:
            h.update(p.encode("utf-8"))
            h.update(f.read())
    h.update(json.dumps(PENGETAHUAN_TAMBAHAN, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    h.update(f"{config.EMBED_NAME}|{config.MAX_CHARS_CHUNK}".encode("utf-8"))
    return h.hexdigest()

def index_up_to_date() -> bool:
    if not (CHUNKS_FILE.exists() and EMB_FILE.exists() and MANIFEST_FILE.exists()):
        return False
    try:
        manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return manifest.get("fingerprint") == fingerprint()

def build_index(embedder=None):
    # Bangun indeks dari PDF di dan simpan ke storage/. Mengembalikan (chunks, embeddings)
    from .models import load_embedder

    chunks = muat_chunks()
    embedder = embedder or load_embedder()
    log.info("Membuat embedding untuk %d chunk ...", len(chunks))
    emb = embedder.encode(
        [c["indeks"] for c in chunks],
        batch_size=16, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False,
    ).astype("float32")

    config.STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    CHUNKS_FILE.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    np.save(EMB_FILE, emb)
    
    MANIFEST_FILE.write_text(json.dumps(dict(
        fingerprint=fingerprint(), jumlah_chunk=len(chunks), embed_model=config.EMBED_NAME,
    )), encoding="utf-8")
    log.info("Indeks tersimpan di %s", config.STORAGE_DIR)
    return chunks, emb

def ensure_index(embedder=None) -> bool:
    # Bangun indeks bila belum ada / PDF berubah. Return True jika dibangun ulang.
    if index_up_to_date():
        log.info("Indeks sudah terbaru, tidak perlu dibangun ulang.")
        return False
    log.info("Indeks belum ada atau dokumen berubah -> membangun indeks baru.")
    build_index(embedder)
    return True

# Knowledge base
@dataclass
class KnowledgeBase:
    chunks: list[dict[str, Any]]
    faiss_index: Any
    bm25: Any

def load_knowledge_base() -> KnowledgeBase:
    import faiss
    from rank_bm25 import BM25Okapi

    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    emb = np.load(EMB_FILE).astype("float32")

    # Inner product pada vektor ter-normalisasi = cosine similarity
    faiss_index = faiss.IndexFlatIP(emb.shape[1])
    faiss_index.add(emb)

    bm25 = BM25Okapi([tokenisasi(c["indeks"]) for c in chunks])
    log.info("Knowledge base siap: %d chunk, dimensi embedding %d", len(chunks), emb.shape[1])
    return KnowledgeBase(chunks=chunks, faiss_index=faiss_index, bm25=bm25)
