# 🍌 Bananettes RAG Chatbot API

Backend chatbot tanya-jawab SOP Bananettes menggunakan **FastAPI** dan pendekatan RAG. README ini berfokus pada cara menjalankan API di komputer lokal dan menghubungkannya dengan website tim Full Stack.

Pipeline RAG: parsing PDF terstruktur → chunking per bagian → embedding `bge-m3` + BM25 → RRF → reranker → ambang skor. LLM menggunakan **Gemini API**, sedangkan riwayat percakapan dikelola per sesi melalui Neon/PostgreSQL (atau memori lokal sesuai konfigurasi).

---

## 1. Prasyarat

Pastikan komputer sudah memiliki:

- **Python 3.12.x** (versi yang digunakan pada konfigurasi deployment adalah 3.12.8).
- **Git**, jika repository akan di-clone.
- Koneksi internet saat pertama kali menjalankan proses indexing karena model embedding dan reranker perlu diunduh.
- **Gemini API Key** untuk menghasilkan jawaban chatbot.
- File PDF SOP Bananettes yang akan dijadikan sumber pengetahuan.

> Catatan: proses indexing dan pemuatan model membutuhkan RAM serta ruang penyimpanan yang cukup. Proses pertama dapat memerlukan waktu lebih lama karena model perlu diunduh dan indeks perlu dibuat.

## 2. Struktur proyek

```text
 doc/                      PDF SOP Bananettes
 app/
   config.py               Pengaturan aplikasi dari .env
   parsing.py              Parsing PDF
   chunking.py             Chunking dan PENGETAHUAN_TAMBAHAN
   indexing.py             Embedding FAISS + BM25, simpan/muat indeks
   models.py               Memuat model embedding dan reranker
   retrieval.py            Hybrid search → RRF → rerank → ambang skor
   prompts.py              System prompt, prompt rewrite, pesan baku
   llm.py                  Pemanggil Gemini (retry dan fallback)
   chatbot.py              Alur RAG
   history.py              Riwayat chat: Neon PostgreSQL / memori
   schemas.py              Skema request dan response API
   main.py                 Aplikasi FastAPI
 scripts/
   build_index.py          Membangun indeks dan melihat daftar chunk
   evaluate_retrieval.py   Menguji kualitas retrieval
   chat_cli.py             Chatbot melalui terminal
 tests/
   test_smoke.py           Tes alur tanpa mengunduh model / memanggil Gemini
 requirements.txt
 .env.example
```

## 3. Setup dan menjalankan di Windows (lokal)

Jalankan perintah berikut dari **folder utama repository** (folder yang berisi `requirements.txt`). Contoh perintah menggunakan PowerShell.

### Langkah 1 — Buat virtual environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Jika PowerShell menolak aktivasi karena execution policy, jalankan perintah berikut pada terminal PowerShell tersebut, lalu ulangi aktivasi:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Jika menggunakan Command Prompt (CMD), aktivasi dengan:

```bat
.venv\Scripts\activate.bat
```

### Langkah 2 — Install dependency

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Langkah 3 — Siapkan environment variable

Salin `.env.example` menjadi `.env`:

```powershell
Copy-Item .env.example .env
```

Buka file `.env`, kemudian isi konfigurasi yang diperlukan. Minimal, masukkan **Gemini API Key** pada variabel `GEMINI_API_KEY`. Periksa `.env.example` untuk daftar nama variabel dan nilai default yang tersedia.

Konfigurasi lain yang perlu diperhatikan:

- `API_KEY`: kunci untuk melindungi endpoint API selain `/health`. Jika diisi, setiap request ke endpoint tersebut harus menyertakan header `X-API-Key` dengan nilai yang sama.
- `DATABASE_URL`: connection string PostgreSQL/Neon untuk menyimpan riwayat chat. Untuk pengembangan lokal, ikuti konfigurasi yang tersedia di `.env.example`; modul history juga memiliki opsi penyimpanan memori.
- Variabel model dan retrieval: gunakan nilai default terlebih dahulu. Ubah hanya jika memang diperlukan.

> Jangan commit atau membagikan file `.env`. Jangan pernah memasukkan `GEMINI_API_KEY`, `API_KEY`, atau kredensial database ke kode frontend maupun repository publik.

### Langkah 4 — Masukkan dokumen SOP

Letakkan PDF SOP yang digunakan chatbot ke folder `doc/`.

```text
 doc/
   SOP_Inventory.pdf
   SOP_Operasional.pdf
```

Nama file di atas hanya contoh. Gunakan dokumen SOP yang benar dan sudah disetujui untuk digunakan dalam proyek.

### Langkah 5 — Bangun indeks RAG

Jalankan:

```powershell
python scripts/build_index.py
```

Script ini memproses PDF di folder `doc/`, membangun indeks embedding dan BM25, lalu menyimpan indeks ke folder `storage/`. Pada eksekusi pertama, model embedding dan reranker mungkin perlu diunduh sehingga prosesnya membutuhkan waktu dan koneksi internet.

Setelah indexing selesai, daftar chunk yang terbentuk juga dapat diperiksa melalui output script.

### Langkah 6 — (Disarankan) Evaluasi retrieval

```powershell
python scripts/evaluate_retrieval.py
```

Script ini digunakan untuk mengevaluasi kemampuan retrieval. Jalankan setelah indexing, terutama jika dokumen atau konfigurasi retrieval berubah.

### Langkah 7 — Jalankan chatbot melalui terminal (opsional)

Sebelum menghubungkan API ke website, chatbot dapat diuji secara langsung melalui CLI:

```powershell
python scripts/chat_cli.py --debug
```

### Langkah 8 — Jalankan FastAPI

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Jika berhasil, API berjalan di:

- Base URL lokal: `http://localhost:8000`
- Dokumentasi Swagger: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

Biarkan terminal server tetap berjalan selama website mengakses API. Untuk menghentikan server, tekan `Ctrl + C`.

### Langkah 9 — Pastikan API siap

Buka `http://localhost:8000/health` atau periksa melalui Swagger. Status dapat berupa:

- `loading`: model sedang dimuat; tunggu hingga selesai.
- `ready`: chatbot siap menerima request.
- `error`: terjadi masalah saat pemuatan; periksa log pada terminal backend.

Model dimuat di latar belakang saat server mulai berjalan. Karena itu, server bisa aktif sebelum chatbot berstatus `ready`.

---

## 4. Integrasi dengan website Full Stack

Selama pengembangan lokal, tim Full Stack dapat menggunakan base URL berikut:

```text
http://localhost:8000
```

Jika frontend dan backend website dijalankan pada komputer yang sama, website dapat mengirim request ke alamat tersebut. Namun, **jangan mengekspos `API_KEY` ke browser/frontend**. Pola yang disarankan adalah:

1. Browser mengirim request ke backend website (misalnya Express).
2. Backend website meneruskan request ke FastAPI RAG.
3. Backend website menyertakan header `X-API-Key` dari environment variable server-side.
4. Backend website mengembalikan response RAG ke browser.

Dengan demikian, API key RAG tidak terlihat oleh pengguna website.

### Header autentikasi

Semua endpoint selain `/health` memerlukan header berikut apabila `API_KEY` di `.env` diisi:

```http
X-API-Key: <nilai API_KEY>
```

Jika `API_KEY` tidak diisi, autentikasi header tersebut tidak diwajibkan oleh konfigurasi ini.

## 5. Kontrak endpoint API

| Method | Endpoint | Fungsi |
|---|---|---|
| `GET` | `/health` | Memeriksa status pemuatan chatbot (`loading`, `ready`, atau `error`). Tidak memerlukan API key. |
| `POST` | `/chat` | Mengirim pertanyaan dan menerima jawaban beserta sumber dokumen. |
| `GET` | `/history/{session_id}` | Mengambil riwayat percakapan untuk satu sesi (maksimal 100 giliran terakhir). |
| `POST` | `/reset` | Menghapus riwayat satu sesi untuk memulai percakapan baru. |

### POST `/chat`

**Request** — untuk pesan pertama, kirim `session_id` dengan nilai `null`:

```json
{
  "message": "Apa yang harus dilakukan jika ada bahan baku kedaluwarsa?",
  "session_id": null
}
```

**Contoh response:**

```json
{
  "session_id": "3f2b8c1e9a7d4e5f8b6a0c1d2e3f4a5b",
  "answer": "Pisahkan bahan yang rusak atau kedaluwarsa dari bahan lain [1] ...",
  "sources": [
    {
      "ref": 1,
      "document": "SOP - Inventory",
      "section": "Penanganan Bahan Baku Rusak atau Kedaluwarsa",
      "page": "3"
    }
  ],
  "found": true,
  "standalone_question": "Apa yang harus dilakukan jika ada bahan baku yang kedaluwarsa?",
  "elapsed_seconds": 2.41
}
```

**Hal yang perlu diperhatikan oleh tim Full Stack:**

- Simpan `session_id` dari response pertama. Sertakan kembali `session_id` tersebut pada request `/chat` berikutnya agar chatbot dapat memahami konteks pertanyaan lanjutan dalam sesi yang sama.
- Format `session_id`: 8–64 karakter, hanya huruf, angka, underscore (`_`), atau hyphen (`-`).
- Gunakan `session_id` yang sama untuk mengambil riwayat melalui `/history/{session_id}` atau menghapus riwayat melalui `/reset`.
- `sources` berisi referensi sumber. Nilai `ref` sesuai dengan penanda seperti `[1]` atau `[2]` di dalam `answer`; frontend dapat menggunakannya untuk menampilkan sumber, tautan, atau tooltip.
- `found: false` berarti informasi tidak ditemukan di dokumen atau pesan merupakan sapaan. Frontend dapat menggunakan nilai ini untuk membedakan jawaban yang didukung dokumen dari kondisi tersebut.
- `elapsed_seconds` menunjukkan waktu pemrosesan request.

### Kode error yang perlu ditangani

| HTTP status | Arti |
|---|---|
| `401` | API key salah atau tidak sesuai. |
| `422` | Format atau isi input tidak valid. |
| `429` | Terlalu banyak request dalam satu periode. |
| `502` | Gemini API mengalami masalah. |
| `503` | Chatbot masih memuat model atau gagal dimuat. Response dapat menyertakan header `Retry-After`. |

Untuk endpoint yang membutuhkan API key, contoh request menggunakan `curl`:

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -H "X-API-Key: <API_KEY>" \
  -d '{"message":"Apakah Bananettes menerima pembayaran COD?","session_id":null}'
```

Endpoint dan skema request/response juga dapat dicoba langsung melalui Swagger di `http://localhost:8000/docs`.

---

## 6. Jika dokumen SOP berubah

Jika ada PDF yang ditambah, diganti, atau dihapus di folder `doc/`, restart server. Aplikasi mendeteksi perubahan berdasarkan sidik jari isi PDF dan membangun ulang indeks secara otomatis. Untuk memastikan indeks dan hasil retrieval sesuai, jalankan kembali:

```powershell
python scripts/build_index.py
python scripts/evaluate_retrieval.py
```

Teks yang hanya tersedia sebagai gambar di dalam PDF perlu ditambahkan secara manual ke bagian `PENGETAHUAN_TAMBAHAN` pada `app/chunking.py`.

## 7. Pengujian

Untuk menjalankan tes:

```powershell
pip install pytest httpx
pytest -q
```

Berdasarkan konfigurasi proyek saat ini, tersedia 15 tes smoke test yang menggunakan model dan Gemini tiruan, sehingga tidak perlu mengunduh model atau menggunakan API key Gemini untuk menjalankan tes tersebut.

## 8. Troubleshooting singkat

| Kendala | Hal yang perlu diperiksa |
|---|---|
| `GEMINI_API_KEY` tidak terbaca | Pastikan file bernama `.env`, berada di root proyek, dan variabel diisi dengan benar. Restart server setelah mengubah `.env`. |
| Chatbot berstatus `loading` | Tunggu proses pemuatan model selesai dan periksa log terminal. |
| Chatbot berstatus `error` atau endpoint mengembalikan `503` | Periksa log terminal, ketersediaan model, RAM, dan konfigurasi environment. |
| Jawaban tidak menemukan informasi yang sebenarnya ada di SOP | Periksa apakah PDF sudah berada di `doc/` dan indeks sudah terbentuk. Jalankan ulang indexing dan evaluasi retrieval. |
| Pertanyaan lanjutan tidak memahami konteks | Pastikan frontend mengirim kembali `session_id` yang sama untuk percakapan dalam satu sesi. |
| Request mendapat `401` | Pastikan nilai header `X-API-Key` sama dengan `API_KEY` pada `.env` backend RAG. |
| Request mendapat `502` | Periksa koneksi internet, API key, kuota, dan status Gemini API. |

---

## 9. Catatan deployment

Untuk deployment, rancangan proyek menggunakan **Render + Neon + Vercel** tanpa Docker:

1. **Neon**: buat database PostgreSQL dan gunakan connection string pooled sebagai `DATABASE_URL`. Tabel riwayat dibuat otomatis.
2. **GitHub**: repository harus private. PDF SOP di folder `doc/` merupakan dokumen internal; pastikan akses repository dibatasi.
3. **Render**: deploy FastAPI menggunakan `render.yaml` atau konfigurasi Web Service. Build command: `pip install -r requirements.txt && python scripts/build_index.py`. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`. Health check: `/health`.
4. **Vercel / backend website**: simpan URL API dan API key sebagai environment variable server-side. Browser sebaiknya memanggil backend website, bukan FastAPI secara langsung dengan API key.

### Catatan kebutuhan RAM

Model embedding `bge-m3` dan reranker `bge-reranker-v2-m3` masing-masing memiliki sekitar 570 juta parameter. Keduanya dapat membutuhkan beberapa GB RAM dalam float32. Konfigurasi deployment pada `render.yaml` menggunakan `TORCH_DTYPE=bfloat16` untuk mengurangi penggunaan RAM; setelah mengubah dtype, jalankan `python scripts/evaluate_retrieval.py` untuk memastikan kualitas retrieval tidak menurun.

### Catatan biaya Gemini

Satu pertanyaan dapat memicu dua panggilan LLM: query rewrite menggunakan model `gemini-3.5-flash-lite`, lalu pembuatan jawaban menggunakan `gemini-3.6-flash`. `USE_QUERY_REWRITE=false` dapat mengurangi panggilan, tetapi kualitas pemahaman pertanyaan lanjutan dapat sedikit menurun. Atur batas anggaran/kuota di Google AI Studio.

## 10. Tuning konfigurasi

Pengaturan retrieval dapat disesuaikan melalui `.env` tanpa mengubah kode:

| Gejala | Penyesuaian |
|---|---|
| Informasi tidak ditemukan padahal ada di dokumen | Turunkan `RERANK_MIN_SCORE` (misalnya `0.01`) atau naikkan `TOP_K_FINAL` ke `6–8`. |
| Bot menjawab di luar dokumen | Naikkan `RERANK_MIN_SCORE` (misalnya `0.08–0.15`). |
| Pertanyaan lanjutan salah dipahami | Pastikan `USE_QUERY_REWRITE=true` dan sesuaikan `MEMORY_TURNS`. |
| Kualitas jawaban kurang sesuai | Periksa `GEMINI_THINKING_LEVEL` atau aturan pada `app/prompts.py`. |
| Model Gemini berubah atau tidak tersedia | Sesuaikan `GEMINI_MODEL` atau `GEMINI_MODEL_REWRITE`. |

---

## Checklist singkat untuk tim Full Stack

- [ ] Backend RAG berhasil dijalankan di `http://localhost:8000`.
- [ ] Status `/health` sudah `ready`.
- [ ] Request `POST /chat` berhasil dari Swagger atau backend website.
- [ ] Backend website mengirim header `X-API-Key` jika `API_KEY` diaktifkan.
- [ ] `session_id` disimpan dan dikirim kembali pada pesan berikutnya.
- [ ] Jawaban dan `sources` ditampilkan di UI.
- [ ] Kondisi `found: false` dan error HTTP ditangani di UI.
