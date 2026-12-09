"""Pencarian hybrid untuk AI Assistant: embedding Gemini (dense) + BM25 (kata) + TF-IDF karakter, digabung dengan RRF.

Pendekatan diadaptasi dari RAG Puterayasa (repo AI_Engineer): hybrid search + Reciprocal Rank Fusion,
tokenisasi BM25 dengan stemmer Sastrawi. Bedanya, embedding tidak dihitung model lokal (bge-m3 + torch butuh
beberapa GB RAM), tetapi lewat Gemini API, dan reranker tidak dipakai, supaya muat di Render Free (512 MB).

- Embedding dokumen dihitung SEKALI saat build (scripts/bangun_asisten.py) dan disimpan di model/asisten.joblib.
- Saat menjawab, hanya pertanyaan yang di-embed (satu panggilan Gemini). Bila gagal, pencarian tetap jalan
  dengan BM25 + TF-IDF saja.
"""
from __future__ import annotations

import logging
import math
import os
import re
from collections import Counter
from functools import lru_cache

import httpx
import numpy as np

log = logging.getLogger("ae.pencarian")

EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:{aksi}"
EMBED_DIM = 768
RRF_K = 60

STOPWORDS_ID = set("""
yang dan di ke dari untuk pada dengan atau ini itu adalah ialah dalam akan oleh juga sebagai serta agar supaya
karena saat ketika jika apabila bila sudah telah belum masih para saya kami kita anda kamu dia mereka nya lah
kah pun bisa dapat harus perlu apa siapa kapan dimana mana bagaimana berapa mengapa kenapa yaitu yakni tersebut
tentang terhadap antara atas bawah sebelum sesudah setelah hingga sampai lalu kemudian tetapi namun hanya lebih sangat
""".split())


def model_embedding() -> str:
    return os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")


# ---------- BM25 ----------

@lru_cache(maxsize=1)
def _stemmer():
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    return StemmerFactory().create_stemmer()


@lru_cache(maxsize=20000)
def _stem(kata: str) -> str:
    return _stemmer().stem(kata)


def tokenisasi(teks: str) -> list[str]:
    kata = re.findall(r"[a-z0-9]+", teks.lower())
    return [_stem(k) for k in kata if k not in STOPWORDS_ID and len(k) > 1]


def bangun_bm25(dokumen_token: list[list[str]]) -> dict:
    """Data BM25 Okapi (k1=1.5, b=0.75) sebagai dict biasa supaya mudah disimpan dengan joblib."""
    n = len(dokumen_token)
    df = Counter(t for tok in dokumen_token for t in set(tok))
    idf = {t: math.log((n - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}
    return {"tf": [dict(Counter(tok)) for tok in dokumen_token], "panjang": [len(t) for t in dokumen_token],
            "rata": sum(len(t) for t in dokumen_token) / max(n, 1), "idf": idf, "k1": 1.5, "b": 0.75}


def skor_bm25(bm25: dict, query: str) -> np.ndarray:
    tok = tokenisasi(query)
    k1, b, rata = bm25["k1"], bm25["b"], bm25["rata"]
    skor = np.zeros(len(bm25["tf"]))
    for i, (tf, pj) in enumerate(zip(bm25["tf"], bm25["panjang"])):
        s = 0.0
        for t in tok:
            f = tf.get(t)
            if f:
                s += bm25["idf"][t] * f * (k1 + 1) / (f + k1 * (1 - b + b * pj / rata))
        skor[i] = s
    return skor


# ---------- RRF ----------

def rrf(peringkat: list[list[int]], bobot: list[float], k: int = RRF_K) -> dict[int, float]:
    nilai: dict[int, float] = {}
    for urut, w in zip(peringkat, bobot):
        for posisi, i in enumerate(urut):
            nilai[i] = nilai.get(i, 0.0) + w / (k + posisi + 1)
    return nilai


# ---------- Embedding Gemini ----------

def _normal(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)


def embed_dokumen(teks: list[str], kunci: str, batch: int = 50) -> np.ndarray:
    """Dipakai saat build (sinkron). Gagal = exception, supaya build tidak diam-diam tanpa embedding."""
    model = model_embedding()
    hasil = []
    with httpx.Client(timeout=60) as client:
        for i in range(0, len(teks), batch):
            body = {"requests": [{"model": f"models/{model}", "content": {"parts": [{"text": t}]},
                                  "taskType": "RETRIEVAL_DOCUMENT", "outputDimensionality": EMBED_DIM}
                                 for t in teks[i:i + batch]]}
            r = client.post(EMBED_URL.format(model=model, aksi="batchEmbedContents"), json=body,
                            headers={"x-goog-api-key": kunci})
            r.raise_for_status()
            hasil += [e["values"] for e in r.json()["embeddings"]]
    return _normal(np.array(hasil))


async def embed_pertanyaan(teks: str) -> np.ndarray | None:
    """Embedding satu pertanyaan. None bila tidak ada kunci atau Gemini gagal (pencarian pakai BM25 + TF-IDF)."""
    kunci = os.getenv("GEMINI_API_KEY", "")
    if not kunci:
        return None
    model = model_embedding()
    body = {"content": {"parts": [{"text": teks}]}, "taskType": "RETRIEVAL_QUERY", "outputDimensionality": EMBED_DIM}
    try:
        async with httpx.AsyncClient(timeout=float(os.getenv("GEMINI_EMBED_TIMEOUT_S", "5"))) as client:
            r = await client.post(EMBED_URL.format(model=model, aksi="embedContent"), json=body,
                                  headers={"x-goog-api-key": kunci})
        if r.status_code != 200:
            log.warning("Embedding Gemini HTTP %s, pakai pencarian kata saja", r.status_code)
            return None
        return _normal(np.array(r.json()["embedding"]["values"]))
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        log.warning("Embedding Gemini gagal (%s), pakai pencarian kata saja", type(exc).__name__)
        return None
