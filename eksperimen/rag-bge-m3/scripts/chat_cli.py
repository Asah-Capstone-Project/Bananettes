# Chat di terminal (tanpa server) untuk mencoba chatbot + Gemini.

import _path
import argparse
import logging

from app import config
from app.chatbot import RAGChatbot
from app.indexing import ensure_index, load_knowledge_base
from app.models import load_embedder, load_reranker
from app.retrieval import Retriever

logging.basicConfig(level=logging.WARNING)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    print("Memuat model ...")
    embedder = load_embedder()
    ensure_index(embedder)
    bot = RAGChatbot(Retriever(load_knowledge_base(), embedder, load_reranker()))
    riwayat = []
    print("Siap. Ketik pertanyaan (\"keluar\" untuk berhenti).\n")
    while True:
        try:
            q = input("🧑 Anda : ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"keluar", "exit", "quit"}:
            break
        if not q:
            continue
        hasil = bot.jawab(q, riwayat, debug=args.debug)
        print("🤖 Bot  :", hasil["jawaban"])
        if hasil["sumber"]:
            print("\n📚 Sumber:")
            for s in hasil["sumber"]:
                print(f"  [{s['no']}] {s['dokumen']} — {s['bagian']} (hal. {s['halaman']})")
        print(f"⏱️ {hasil['waktu']:.1f} detik\n")
        riwayat.append((q, hasil["jawaban"]))
        riwayat = riwayat[-config.MEMORY_TURNS:]

if __name__ == "__main__":
    main()
