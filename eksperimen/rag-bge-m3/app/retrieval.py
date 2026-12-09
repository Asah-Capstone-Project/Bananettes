# Pipeline retrieval

import threading
from collections import defaultdict

import numpy as np

from . import config
from .indexing import KnowledgeBase, tokenisasi

def rrf(daftar_hasil, bobot=None, k: int = config.RRF_K):
    nilai = defaultdict(float)
    for j, hasil in enumerate(daftar_hasil):
        w = bobot[j] if bobot else 1.0
        for rank, (i, _) in enumerate(hasil):
            nilai[i] += w / (k + rank + 1)
    return sorted(nilai.items(), key=lambda x: -x[1])

class Retriever:
    def __init__(self, kb: KnowledgeBase, embedder, reranker):
        self.kb = kb
        self.chunks = kb.chunks
        self.embedder = embedder
        self.reranker = reranker
        self._lock = threading.Lock()

    def cari_dense(self, query: str, k: int):
        with self._lock:
            q = self.embedder.encode(
                [query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            ).astype("float32")
        skor, idx = self.kb.faiss_index.search(q, k)
        return [(int(i), float(s)) for i, s in zip(idx[0], skor[0]) if i >= 0]

    def cari_bm25(self, query: str, k: int):
        tok = tokenisasi(query)
        if not tok:
            return []
        skor = self.kb.bm25.get_scores(tok)
        urut = np.argsort(skor)[::-1][:k]
        return [(int(i), float(skor[i])) for i in urut if skor[i] > 0]

    # Skor relevansi 0-1 untuk tiap pasangan (query, teks.
    def skor_reranker(self, query: str, daftar_teks):
        with self._lock:
            s = np.asarray(
                self.reranker.predict([(query, t) for t in daftar_teks], batch_size=16, show_progress_bar=False),
                dtype="float64")
        if s.size and (s.min() < 0 or s.max() > 1):
            s = 1.0 / (1.0 + np.exp(-s))
        return s

    # Melakukan retrieve
    def retrieve(self, query: str, query_tambahan=()):
        semua_query = [query] + [q for q in query_tambahan if q and q.strip().lower() != query.strip().lower()]
        hasil, bobot = [], []
        for n, q in enumerate(semua_query):
            w = 1.0 if n == 0 else 0.6
            hasil.append(self.cari_dense(q, config.TOP_K_DENSE)); bobot.append(w)
            hasil.append(self.cari_bm25(q, config.TOP_K_BM25));   bobot.append(w)

        kandidat = [i for i, _ in rrf(hasil, bobot)[:config.TOP_K_KANDIDAT]]
        if not kandidat:
            return [], []
        skor = self.skor_reranker(query, [self.chunks[i]["indeks"] for i in kandidat])
        ranked = sorted(zip(kandidat, skor.tolist()), key=lambda x: -x[1])

        top = ranked[0][1]
        batas = max(config.RERANK_MIN_SCORE, config.RERANK_REL_SKOR * top)
        terpilih = [(i, s) for i, s in ranked[:config.TOP_K_FINAL] if s >= batas]

        # urutkan sesuai posisi di dokumen agar alur bacaan runtut
        terpilih.sort(key=lambda x: x[0])
        return terpilih, ranked