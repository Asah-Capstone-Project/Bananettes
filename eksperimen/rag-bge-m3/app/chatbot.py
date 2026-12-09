# Chatbot RAG: rewrite query + hybrid retrieval + rerank + generasi Gemini.

import logging
import re
import time

from . import config
from .llm import llm_generate
from .prompts import (
    POLA_SMALLTALK, POLA_TIDAK_ADA, PESAN_TIDAK_ADA, PROMPT_REWRITE, SAPAAN, SYSTEM_PROMPT, TERIMA_KASIH,
)
from .retrieval import Retriever

log = logging.getLogger(__name__)

def bersihkan_sitasi(teks: str) -> str:
    return re.sub(r"\s*(\[\d+\])+", "", teks).strip()

def potong(teks: str, n: int) -> str:
    return teks if len(teks) <= n else teks[:n].rstrip() + "…"

class RAGChatbot:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever
        self.chunks = retriever.chunks

    # query rewriting (follow-up -> pertanyaan mandiri + variasi pencarian)
    def tulis_ulang_query(self, pertanyaan, riwayat):
        if riwayat:
            r = "\n".join(f"Pengguna: {u}\nAsisten: {potong(bersihkan_sitasi(a), 300)}"
                          for u, a in riwayat[-config.MEMORY_TURNS:])
        else:
            r = "(belum ada riwayat)"
        msgs = [{"role": "system", "content": PROMPT_REWRITE},
                {"role": "user", "content": f"RIWAYAT PERCAKAPAN:\n{r}\n\nPERTANYAAN TERAKHIR: {pertanyaan}"}]
        try:
            out = llm_generate(msgs, max_new_tokens=config.MAX_NEW_TOKENS_REWRITE, model=config.GEMINI_MODEL_REWRITE)
        except Exception as e:
            log.warning("Rewrite gagal, memakai pertanyaan asli: %s", e)
            return pertanyaan, []
        m = re.search(r"^\s*PERTANYAAN\s*:\s*(.+)$", out, re.M)
        mandiri = m.group(1).strip() if m else pertanyaan
        if not (5 <= len(mandiri) <= 300):
            mandiri = pertanyaan
        variasi = [v.strip() for v in re.findall(r"^\s*VARIASI\s*\d*\s*:\s*(.+)$", out, re.M)][:2]
        return mandiri, variasi

    # penyusunan prompt
    def susun_pesan(self, pertanyaan, mandiri, terpilih, riwayat):
        konteks = "\n\n".join(
            f"[{n}] Sumber: {self.chunks[i]['dokumen']} — {self.chunks[i]['path']} (hal. {self.chunks[i]['hal']})\n"
            f"{self.chunks[i]['body']}"
            for n, (i, _) in enumerate(terpilih, 1))
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for u, a in riwayat[-config.MEMORY_TURNS:]:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": bersihkan_sitasi(a)})
        isi = f"KONTEKS DOKUMEN SOP:\n{konteks}\n\n---\nPERTANYAAN: {pertanyaan}"
        if mandiri.strip().lower() != pertanyaan.strip().lower():
            isi += f"\n(Maksud pertanyaan: {mandiri})"
        isi += "\n\nJawab dalam Bahasa Indonesia, hanya berdasarkan konteks di atas, dan sertakan nomor sumber seperti [1]."
        msgs.append({"role": "user", "content": isi})
        return msgs

    # daftar sumber (terstruktur, untuk ditampilkan di website)
    def daftar_sumber(self, jawaban, terpilih):
        dipakai = sorted({int(n) for n in re.findall(r"\[(\d+)\]", jawaban) if 1 <= int(n) <= len(terpilih)})
        if not dipakai:
            if POLA_TIDAK_ADA.search(jawaban):
                return []
            dipakai = list(range(1, len(terpilih) + 1))
        out = []
        for n in dipakai:
            c = self.chunks[terpilih[n - 1][0]]
            out.append(dict(no=n, dokumen=c["dokumen"], bagian=c["path"], halaman=c["hal"]))
        return out

    # inti
    def jawab(self, pertanyaan: str, riwayat=None, debug: bool = False) -> dict:
        riwayat = list(riwayat or [])
        pertanyaan = pertanyaan.strip()
        t0 = time.time()
        if not pertanyaan:
            return dict(jawaban="", sumber=[], mandiri="", variasi=[], ditemukan=False, waktu=0.0)

        if len(pertanyaan.split()) <= 5 and POLA_SMALLTALK.match(pertanyaan):
            teks = TERIMA_KASIH if re.search(r"terima|makasih|thank", pertanyaan, re.I) else SAPAAN
            return dict(jawaban=teks, sumber=[], mandiri=pertanyaan, variasi=[], ditemukan=False,
                        waktu=time.time() - t0)

        # tulis ulang pertanyaan (follow-up: mandiri) + variasi pencarian
        if config.USE_QUERY_REWRITE:
            mandiri, variasi = self.tulis_ulang_query(pertanyaan, riwayat)
        else:
            mandiri, variasi = pertanyaan, []

        # 2) retrieval hybrid + rerank
        terpilih, ranked = self.retriever.retrieve(mandiri, variasi)
        if debug:
            print(f"\n[DEBUG] pertanyaan mandiri: {mandiri}\n[DEBUG] variasi: {variasi}")
            ids = {i for i, _ in terpilih}
            for i, s in ranked[:8]:
                print(f"[DEBUG] {'✅' if ids and i in ids else '  '} {s:.3f} | [{i}] {self.chunks[i]['path'][:80]}")
            print()

        # 3) generasi
        if not terpilih:
            jawaban, sumber = PESAN_TIDAK_ADA, []
        else:
            jawaban = llm_generate(self.susun_pesan(pertanyaan, mandiri, terpilih, riwayat))
            sumber = self.daftar_sumber(jawaban, terpilih)

        ditemukan = bool(terpilih) and not POLA_TIDAK_ADA.search(jawaban)
        return dict(jawaban=jawaban, sumber=sumber, mandiri=mandiri, variasi=variasi,
                    ditemukan=ditemukan, waktu=time.time() - t0)
