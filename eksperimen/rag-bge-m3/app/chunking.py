# Chunking berbasis struktur + pengetahuan tambahan.

import glob
import os

from . import config
from .parsing import parse_semua_pdf

MAX_CHARS_CHUNK = config.MAX_CHARS_CHUNK

# Pengetahuan tambahan
PENGETAHUAN_TAMBAHAN = [
    dict(
        dokumen="SOP Pesanan",
        judul_dokumen="PROSEDUR PENGELOLAAN PESANAN DAN PENGIRIMAN",
        path=["Prosedur Penerimaan Pesanan", "Pesanan melalui WhatsApp", "Format order WhatsApp (dari gambar di halaman 3)"],
        halaman=[3],
        baris=[
            "Format pesan yang dikirim kepada pelanggan untuk mengisi order via WhatsApp:",
            "- Pembuka: \"Mohon diisi format ordernya kak\"",
            "- Nama: (nama pelanggan)",
            "- Orderan & Jumlah: (contoh: 1 banana cake original & 1 choco cheese half)",
            "- No HP: (nomor HP pelanggan)",
            "- Tanggal pengambilan: (contoh: 23 November 2026)",
            "- Jam pengambilan: (contoh: 16.00)",
            "- Pick up by: (contoh: gojek)",
            "- Extra Paperbag Rp4.000: (jumlah paperbag tambahan)",
            "- Min Belanja Rp120.000 Free Paperbag (belanja minimal Rp120.000 gratis paperbag)",
            "- Alamat Bananettes: Jl. Swamandala VII No.03, Denpasar",
            "- Jika pick up menggunakan ojol, mohon dari customer yang memesan",
            "- Pembayaran: TRANSFER ONLY, tidak menerima COD",
            "- Penutup: \"Thank you for your order\"",
        ],
    ),
    dict(
        dokumen="SOP Inventory",
        judul_dokumen="DATA INVENTARIS BAHAN BAKU DAN PROSEDUR PENGECEKAN STOK",
        path=["Ringkasan struktur tim Bananettes (dirangkum dari Pembagian Tanggung Jawab)"],
        halaman=[2],
        baris=[
            "- Owner Bananettes: Ni Putu Ayu Dinda Astuti.",
            "- Production Staff: Indrastuti.",
            "- Owner mengawasi persediaan, menyetujui pembelian bahan, mengatur anggaran, dan memeriksa laporan inventaris.",
            "- Production Staff memeriksa stok harian, mencatat bahan masuk/keluar, dan melaporkan stok minimum serta bahan rusak/kedaluwarsa.",
        ],
    ),
]

# Chunking berbasis STRUKTUR
def buat_chunks(sections, max_chars=MAX_CHARS_CHUNK):
    hasil = []
    for s in sections:
        path = " > ".join(s["path"]) if s["path"] else "Pengantar dokumen"
        hal = s["halaman"]
        hal_txt = str(hal[0]) if len(hal) == 1 else f"{hal[0]}–{hal[-1]}"

        grup, cur, n = [], [], 0
        for b in s["baris"]:
            if cur and n + len(b) > max_chars:
                grup.append(cur)
                cur = cur[-1:]
                n = sum(len(x) + 1 for x in cur)
            cur.append(b)
            n += len(b) + 1
        if cur:
            grup.append(cur)

        for j, g in enumerate(grup, 1):
            path_j = path if len(grup) == 1 else f"{path} (bagian {j}/{len(grup)})"
            body = "\n".join(g)
            hasil.append(dict(
                dokumen=s["dokumen"], judul_dokumen=s["judul_dokumen"],
                path=path_j, hal=hal_txt, body=body,

                # teks yang di-embed / dicari / di-rerank: konteks dokumen + jalur judul + isi
                indeks=f"{s['dokumen']} ({s['judul_dokumen']})\n{path_j}\n{body}",
            ))
    return hasil

def daftar_pdf():
    # Semua file PDF
    return sorted(glob.glob(os.path.join(str(config.DOC_DIR), "**", "*.pdf"), recursive=True))

def muat_chunks():
    # Baca semua PDF lalu Mengembalikan list chunk ber-id.
    if not daftar_pdf():
        raise FileNotFoundError(
            f"Tidak ada file PDF di folder {config.DOC_DIR}. "
            "Masukkan PDF SOP ke folder tersebut lalu jalankan ulang."
        )
    sections = parse_semua_pdf(str(config.DOC_DIR))
    chunks = buat_chunks(sections + PENGETAHUAN_TAMBAHAN)
    for i, c in enumerate(chunks):
        c["id"] = i
    return chunks