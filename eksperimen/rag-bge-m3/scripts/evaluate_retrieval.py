# Evaluasi retrieval TANPA LLM: apakah potongan teks yang benar ikut terambil?

import _path
import logging

from app.indexing import ensure_index, load_knowledge_base
from app.models import load_embedder, load_reranker
from app.retrieval import Retriever

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

# Tiap baris: (pertanyaan, kata/frasa yang HARUS muncul di salah satu potongan hasil retrieval)
UJI_RETRIEVAL = [
    ("Kapan Bananettes didirikan?",                                   "25 Oktober 2023"),
    ("Siapa yang bertugas menerima pesanan lewat WhatsApp?",          "Menerima Pesanan Whatsapp"),
    ("Seminggu sekali harus ngapain soal stok?",                      "Setiap minggu"),
    ("Apa yang dilakukan jika ada bahan baku kedaluwarsa?",           "Memisahkan bahan yang rusak atau kedaluwarsa"),
    ("Apakah pelanggan boleh bayar COD?",                             "TRANSFER ONLY"),
    ("Pesanan GoFood itu untuk produk apa?",                          "Berlaku untuk Banana Nugget"),
    ("Bagaimana standar aroma produk saat QC?",                       "tengik"),
    ("Kalau ada kecelakaan kerja harus bagaimana?",                   "kecelakaan kerja kepada Owner"),
    ("Bagaimana cara menangani komplain pelanggan?",                  "Mendengarkan keluhan pelanggan"),
    ("Apa saja tugas production staff di bagian inventory?",          "Production Staff - Indrastuti"),
    ("Alamat Bananettes di mana?",                                    "Swamandala"),
    ("Apa itu FIFO dan FEFO?",                                        "FEFO"),
    ("Data apa saja yang wajib dicatat saat order masuk?",            "Status pembayaran"),
    ("Minimal belanja berapa supaya dapat paperbag gratis?",          "Rp120.000"),
    ("Apa yang harus dipahami karyawan tentang Banana Strudel?",      "pelipatan pastry"),
    ("Siapa owner Bananettes?",                                       "Ni Putu Ayu Dinda Astuti"),
]
UJI_DI_LUAR_TOPIK = ["Siapa presiden Indonesia saat ini?", "Resep rendang yang enak bagaimana?"]

def evaluasi_retrieval(retriever: Retriever):
    chunks = retriever.chunks
    lolos = 0
    for q, kunci in UJI_RETRIEVAL:
        terpilih, ranked = retriever.retrieve(q)
        teks = " ".join(chunks[i]["indeks"] for i, _ in terpilih).lower()
        ok = kunci.lower() in teks
        lolos += ok
        posisi = next((r + 1 for r, (i, _) in enumerate(ranked) if kunci.lower() in chunks[i]["indeks"].lower()), None)
        print(f"{'✅' if ok else '❌'} {q}\n     harus ada: “{kunci}” | peringkat reranker: {posisi} | dipilih: {len(terpilih)} potongan")
    print(f"\nRecall retrieval: {lolos}/{len(UJI_RETRIEVAL)} = {lolos/len(UJI_RETRIEVAL):.0%}")

    print("\nUji pertanyaan di luar topik (idealnya TIDAK ada / sedikit potongan yang lolos ambang):")
    for q in UJI_DI_LUAR_TOPIK:
        terpilih, ranked = retriever.retrieve(q)
        print(f"  - {q} -> lolos: {len(terpilih)} | skor tertinggi: {ranked[0][1]:.3f}" if ranked
              else f"  - {q} -> tidak ada kandidat")

def main():
    embedder = load_embedder()
    ensure_index(embedder)
    kb = load_knowledge_base()
    evaluasi_retrieval(Retriever(kb, embedder, load_reranker()))

if __name__ == "__main__":
    main()