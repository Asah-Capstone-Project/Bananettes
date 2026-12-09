# Bangun indeks dari PDF.
import _path
import argparse
import logging

import numpy as np

from app import config
from app.chunking import daftar_pdf
from app.indexing import CHUNKS_FILE, build_index, index_up_to_date

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="bangun ulang walau tidak ada perubahan")
    args = ap.parse_args()

    pdfs = daftar_pdf()
    if not pdfs:
        raise SystemExit(f"Tidak ada PDF di {config.DOC_DIR}. Masukkan file PDF SOP ke folder doc/ terlebih dulu.")
    print(f"{len(pdfs)} file PDF ditemukan di {config.DOC_DIR}:")
    for p in pdfs:
        print("  •", p)

    if not args.force and index_up_to_date():
        print("\nIndeks sudah terbaru. Gunakan --force untuk membangun ulang.")
        return

    chunks, _ = build_index()
    panjang = [len(c["body"]) for c in chunks]
    print(f"\nTotal chunk: {len(chunks)} | panjang rata-rata {np.mean(panjang):.0f} karakter "
          f"(min {min(panjang)}, maks {max(panjang)})\n")
    for c in chunks:
        print(f"[{c['id']:>2}] {c['dokumen']:<22} | hal {c['hal']:<4} | {c['path'][:85]}")
    print(f"\nTersimpan: {CHUNKS_FILE.parent}")


if __name__ == "__main__":
    main()