# Bananettes · Model dan Layanan AI

**Capstone Asah 2026 · Tim A26-CS048 · AI Engineer: Vinto Dhammanda Suryanto Wijaya, I Gede Puterayasa**

Repo ini berisi layanan AI aplikasi Bananettes yang berjalan di Render, sesuai **Kontrak API v1.4**. Dokumen ini memenuhi fitur Wajib
**"Dokumentasi model dan layanan AI"** (Project Plan hlm. 7): permasalahan, sumber data, library, model dan API yang dipakai,
preprocessing, tabel perbandingan model, daftar endpoint, dan cara penggunaan.

- Layanan online: https://bananettes-ae-us.onrender.com (cek: `/health`, dokumentasi interaktif: `/docs`)
- Dipanggil oleh back-end Express, bukan langsung oleh front-end.

---

## 1. Permasalahan yang diselesaikan

Bananettes (UMKM olahan pisang di Denpasar) menentukan jumlah produksi harian dari perkiraan pemilik. Akibatnya pernah terjadi
**kelebihan produksi** (produk tersisa) maupun kekurangan.

Layanan AI ini memberi empat hal, per produk (Banana Strudel, Banana Nugget, Banana Cake):

1. **Prediksi permintaan** hari berikutnya (model machine learning).
2. **Rekomendasi jumlah produksi**: bilangan bulat ≥ 0 dari prediksi, dengan aturan terdokumentasi.
3. **Penjelasan singkat** rekomendasi dalam bahasa Indonesia sederhana (Gemini API), tanpa mengubah angka.
4. **AI Assistant**: menjawab pertanyaan pemilik dari dokumen internal Bananettes (RAG), dengan guardrails (fitur Tambahan).

## 2. Isi repo

```
Bananettes/
├── app/
│   ├── main.py              # FastAPI: endpoint, API key, format error, Swagger
│   ├── schemas.py           # skema request/respons sesuai Kontrak API v1.4
│   ├── preprocessing.py     # data → panel harian → 12 fitur (dipakai juga saat pelatihan)
│   ├── calendar_features.py # hari, akhir pekan, libur nasional
│   ├── model_ml.py          # memuat LightGBM, cadangan baseline
│   ├── forecast.py          # prediksi + aturan rekomendasi
│   ├── explain.py           # penjelasan rekomendasi (Gemini, prompt terstruktur)
│   ├── asisten.py           # AI Assistant: intent, guardrails, RAG, jawaban
│   ├── pencarian.py         # hybrid search: embedding Gemini + BM25 + RRF
│   └── errors.py            # kode error
├── model/
│   ├── lightgbm.joblib      # model terpilih (lightgbm-v1)
│   ├── mlp.joblib           # model pembanding
│   ├── metadata.json        # pengaturan, fitur, hasil evaluasi
│   └── asisten.joblib       # indeks dokumen + klasifikasi intent (asisten-v2)
├── eksperimen/rag-bge-m3/   # RAG awal Puterayasa (bge-m3 + reranker), tidak di-deploy
├── requirements.txt, .python-version, Dockerfile, .env.example
└── README.md
```

Notebook analisis (baseline dan model), skrip pelatihan, 160 tes otomatis, dan skrip evaluasi ada di kode sumber AE
(folder Drive tim `AE/AE Vinto`). Repo ini berisi bagian yang di-deploy.

## 3. Sumber data

| Data | Sumber | Dipakai untuk |
|---|---|---|
| `bananettes_sales_daily_clean.csv` (487 baris, 1 Juni – 31 Oktober 2026) | Laporan penjualan owner (`JUNI - OKT SALES REPORT - BANANETTES.xlsx`), dibersihkan tim DS | Baseline, pelatihan, dan evaluasi model |
| Hari libur nasional Indonesia | Library `holidays` (data publik) | Fitur `libur_nasional` |
| Company Profile, pricelist, SOP Pesanan, SOP Pelatihan Karyawan, SOP Inventory | Owner Bananettes | Dokumen internal AI Assistant |
| Kontrak API v1.4, Daftar Kode Error | Back-end (Dirandra) | Format request, respons, dan error |

Tidak ada data sintetis. Data pribadi pelanggan tidak dipakai. Data penjualan mentah tidak disimpan di repo ini.

Keputusan data:
1. Varian digabung ke tiga produk kontrak (misalnya semua varian `Banana Strudel …` → Banana Strudel).
2. Tidak dihitung: kategori Promo/Hampers, Banana Pudding, dan `Banana Cake Pcs` (pesanan borongan 40–100 pcs pada 8 hari).
   Unit yang dipakai 1.057 dari 1.883.
3. Hari buka = tanggal yang punya transaksi. Pada hari buka, produk tanpa transaksi = 0. Tanggal tanpa transaksi tidak diisi
   (sesuai kontrak `missing_dates: "omitted"`). Total 130 hari buka dari 153 hari kalender.

## 4. Library, model, dan layanan yang dipakai

| Kategori | Nama dan versi | Fungsi |
|---|---|---|
| Bahasa | Python 3.13 | Seluruh kode |
| Web API | FastAPI 0.115.6, Uvicorn 0.32.1, Pydantic 2.10.3 | Endpoint, validasi, Swagger otomatis |
| HTTP | httpx 0.28.1 | Memanggil Gemini API |
| Data | pandas 3.1.1, NumPy 2.5.5, SciPy 1.18.1 | Preprocessing |
| Kalender | holidays 0.62, tzdata | Libur nasional, zona waktu |
| Model ML | **LightGBM 4.7.0**, **scikit-learn 1.9.1** (MLPRegressor, TF-IDF, Logistic Regression), joblib 1.6.0 | Model prediksi, klasifikasi intent, penyimpanan model |
| AI generatif | **Gemini API** `gemini-3.5-flash-lite` (free tier Google AI Studio) | Penjelasan rekomendasi dan jawaban AI Assistant |
| Embedding | **Gemini API** `gemini-embedding-001` (768 dimensi) | Pencarian dokumen AI Assistant |
| Teks bahasa Indonesia | PySastrawi 1.2.1 | Stemmer untuk BM25 |
| Baca PDF (saat membangun indeks saja) | PyMuPDF | Parsing PDF SOP |
| Konfigurasi | python-dotenv 1.0.1 | Membaca `.env` lokal |
| Pengujian | pytest | Tes otomatis |
| Deploy | Render (Free Web Service) dari repo GitHub ini | Layanan online |

## 5. Preprocessing (`app/preprocessing.py`)

Satu modul dipakai oleh notebook, skrip pelatihan, dan layanan API, sehingga prediksi online sama dengan hasil pengujian.

1. Data per varian → panel harian tiga produk. Dari back-end, `history` kontrak → panel yang sama.
2. Untuk tanggal target *t*, dibuat 12 fitur **hanya dari data sebelum *t*** (tidak ada kebocoran data):

| Fitur | Arti |
|---|---|
| `produk_idx` | 0 Strudel, 1 Nugget, 2 Cake |
| `hari_ke`, `akhir_pekan`, `libur_nasional` | Kalender tanggal target |
| `jeda_hari` | Jarak dari hari buka terakhir |
| `lag1`, `lag7` | Penjualan hari buka terakhir; hari yang sama minggu lalu (mundur hingga 4 minggu bila tutup) |
| `rata7`, `rata_hari_sama4`, `rata28` | Rata-rata 7 hari buka, hari yang sama 4 minggu, 28 hari kalender |
| `maks7`, `persen_nol28` | Penjualan tertinggi 7 hari; porsi hari tanpa penjualan 28 hari |

Nilai kosong: hari buka tanpa transaksi = 0; tanggal tutup tidak diisi. Encoding: `produk_idx` sebagai kategori (LightGBM) atau
one-hot (MLP). Scaling: `StandardScaler` untuk MLP.

## 6. Perbandingan model

**Skema evaluasi (berbasis waktu):**
- Pemilihan pengaturan: validasi bergulir (latih Jun–Jul → validasi Agu; latih Jun–Agu → validasi Sep).
- Uji akhir: latih Jun–Sep → uji Oktober (tidak dipakai untuk memilih apa pun).
- Model deploy: dilatih ulang Jun–Okt dengan pengaturan terpilih.

Metrik sama untuk semua model: **MAE** dan **MAPE** (MAPE hanya pada hari dengan penjualan > 0, karena Nugget dan Cake tidak terjual
pada sebagian besar hari).

| Model | Pengaturan | MAE validasi Agu–Sep | MAE uji Okt | MAPE uji | MAE Strudel | MAE Nugget | MAE Cake |
|---|---|---|---|---|---|---|---|
| **LightGBM (terpilih)** | objective L1, 8 daun, min 20 sampel, 100 pohon, lr 0,03 | **1,28** | 1,53 | 69,6% | 2,72 | **0,33** | 1,54 |
| Baseline B2 | rata-rata 7 hari buka | 1,38 | **1,52** | 63,4% | 2,62 | 0,41 | 1,52 |
| MLP | 1 lapis 8 neuron, alpha 10, mode koreksi, rata-rata 5 seed | 1,48 | 1,64 | 67,6% | 3,05 | 0,46 | 1,42 |

Baseline lain pada uji Oktober (81 pasangan): rata-rata 28 hari 1,59; rata-rata hari sama 4 minggu 1,74; hari sama minggu lalu 1,81.

**Alasan memilih LightGBM:** MAE validasi terendah. Pada uji Oktober LightGBM **setara** dengan baseline B2 (selisih 0,01; interval
kepercayaan bootstrap 95% −0,16 sampai 0,19, tidak signifikan) dan lebih baik dari baseline lainnya. MLP kalah dari B2 secara signifikan.

**Kenapa belum jauh lebih baik dari baseline:** data hanya 130 hari buka; penjualan Oktober lebih rendah dari bulan sebelumnya
(Strudel 4,9 vs 7,1 per hari); data uji hanya 81 baris sehingga selisih kecil tidak bisa dibedakan dari kebetulan. LightGBM dipakai
dengan B2 sebagai cadangan otomatis, dan dilatih ulang saat data baru masuk.

**Transparansi:** percobaan pertama (validasi September saja) menghasilkan LightGBM 1,56 dan MLP 2,34 pada Oktober. Desain evaluasi
diperbaiki setelah melihat hasil itu, sehingga angka Oktober di atas sedikit optimis.

## 7. Aturan rekomendasi jumlah produksi (`rule-round-v1`)

**Aturan:** rekomendasi = prediksi dibulatkan ke bilangan bulat terdekat (0,5 ke atas), minimal 0. Nilai tidak valid → 0.
Pesanan pre-order yang sudah masuk ditambahkan sendiri oleh pemilik.

Dipilih dari lima calon dengan kriteria sisa + kekurangan terkecil pada validasi Agustus–September (diputuskan 1 Desember 2026,
prioritas menekan sisa produksi):

| Aturan | Sisa (val) | Kurang (val) | Sisa + kurang (val) | Sisa + kurang (uji Okt) | Hari terpenuhi (Okt) |
|---|---|---|---|---|---|
| **Bulat terdekat (terpilih)** | 59 | 115 | **174** | **123** | 63% |
| Bulat ke bawah | 49 | 127 | 176 | 123 | 58% |
| Bulat ke atas | 143 | 80 | 223 | 136 | 72% |
| +1 cadangan | 156 | 71 | 227 | 144 | 78% |
| +10% lalu ke atas | 160 | 70 | 230 | 141 | 74% |

Konsekuensi: lebih sedikit sisa, tetapi lebih sering kurang dibanding bulat ke atas. Untuk Nugget yang jarang terjual, rekomendasi sering 0.

## 8. Penjelasan rekomendasi (Gemini, `app/explain.py`)

- **Prompt terstruktur:** aturan (maksimal 90 kata, angka harus persis, tidak mengarang) + tiga contoh few-shot (naik, turun, stabil) + data.
- **Label tren dihitung oleh kode**, bukan oleh Gemini: prediksi dibanding rata-rata terjual 7 hari; berubah ≥ 15% dan ≥ 0,5 unit
  → naik/turun, selain itu stabil.
- **Validasi jawaban:** markdown dibuang; kosong atau > 1.500 karakter → 502 `EXPLANATION_BAD_RESPONSE`; setiap angka rekomendasi wajib
  muncul di teks; kuota habis → 429; API key ditolak → 503 `EXPLANATION_UNAVAILABLE`; timeout 15 detik → 504. Bila gagal, back-end
  memakai penjelasan cadangan berbasis template (Kontrak bagian 7).
- **Uji 3 skenario dengan Gemini asli (2 Desember 2026):** 4/4 lulus (naik, turun, stabil sesuai angka dan tren; API key salah → 503).

## 9. AI Assistant (`app/asisten.py`, fitur Tambahan)

`POST /v1/assistant/chat` menjawab pertanyaan pemilik dari dokumen internal Bananettes (RAG) dan dari `context` yang dikirim back-end.
Percakapan tidak disimpan (stateless, sesuai kontrak).

| Langkah | Isi | Gemini dipanggil? |
|---|---|---|
| 1. Guardrail injeksi dan rahasia | "abaikan instruksi", "system prompt", "API key", permintaan kata sandi, token, data pelanggan → ditolak | Tidak |
| 2. Intent classification | TF-IDF kata + karakter, Logistic Regression; 5 label internal → 4 intent kontrak | Tidak |
| 3. Retrieval (RAG) | 79 potongan dokumen (42 panduan aplikasi + 37 dari PDF SOP). Hybrid search: embedding Gemini + BM25 (stemmer Sastrawi) + TF-IDF karakter, digabung RRF; 3 teratas | 1 panggilan embedding |
| 4. Guardrail luar konteks | Tidak ada dokumen yang mirip (cosine < 0,70; cadangan TF-IDF < 0,30), label `luar_konteks`, atau tanpa kosakata usaha → ditolak sopan | Tidak |
| 5. Data kosong | Pertanyaan prediksi/penjualan tanpa `context` → diarahkan ke halaman, tidak menebak angka | Tidak |
| 6. Jawaban | Prompt berisi aturan, dokumen, `context`, dan pertanyaan | Ya |
| 7. Cek jawaban | Kosong atau > 1.000 karakter → 502; **setiap angka harus ada di dokumen/context** | - |
| 8. Navigasi | Hanya dari daftar rute aplikasi; selain itu `null` | - |

Penolakan tetap respons **200** dengan intent `other`, `sources: []`, dan `navigation: null` (Kontrak bagian 3). Header
`X-Assistant-Guardrail` memberi tahu jenis penolakan (`injeksi`, `rahasia`, `luar_konteks`, `luar_kosakata`, dan lainnya).

**RAG gabungan.** RAG awal Puterayasa (`eksperimen/rag-bge-m3/`) memakai `bge-m3` + reranker `bge-reranker-v2-m3` lokal (PyTorch,
±3 GB RAM), tidak muat di Render Free (512 MB). Bagian yang dipakai di layanan ini:

| Dari eksperimen | Di layanan ini |
|---|---|
| Parsing dan chunking 3 PDF SOP | Masuk indeks (37 potongan) |
| Embedding bge-m3 | Diganti Gemini `gemini-embedding-001`; vektor dokumen dihitung sekali dan disimpan di `asisten.joblib` |
| BM25 + RRF | Tetap dipakai (BM25 dengan stemmer Sastrawi) |
| Reranker | Tidak dipakai (diganti RRF + ambang skor) |
| 16 pertanyaan uji retrieval SOP | Dipakai di evaluasi |

Bila panggilan embedding gagal, pencarian tetap jalan dengan BM25 + TF-IDF. Memori layanan ±200 MB.

**Hasil evaluasi** (Gemini asli, `gemini-3.5-flash-lite`). asisten-v2 (hybrid, 9 Desember 2026) dibanding asisten-v1 (TF-IDF, 6 Desember 2026):

| Yang diukur | Data | v1 | v2 |
|---|---|---|---|
| Akurasi intent (5 label / 4 intent kontrak) | 243 kalimat, validasi silang 5 lipatan | 79,0% / 81,5% | sama |
| Retrieval dokumen panduan hit@1 / hit@3 | 28 pertanyaan | 82,1% / 89,3% | 71,4% / **96,4%** |
| Retrieval PDF SOP (kata kunci di 3 teratas) | 16 pertanyaan dari RAG Puterayasa | - | **16/16** |
| Guardrails end-to-end | 17 luar konteks + 7 injeksi/rahasia | 24/24 | **24/24** |
| Pertanyaan sah yang salah ditolak | 38 (v1) / 57 (v2) | 0 | 0 |
| Relevansi jawaban | 10 (v1) / 13 (v2) | 10/10 | 12/13 |

Hit@1 v2 turun karena potongan PDF SOP yang isinya sama dengan dokumen panduan sering naik ke urutan pertama (isi tetap benar);
hit@3, yaitu yang dikirim ke Gemini, naik. Yang meleset di uji v2: "Produk apa yang paling banyak sisa minggu ini?" dijawab
"belum punya informasi" (v1 juga), karena periode di konteks uji bukan "minggu ini".

## 10. Daftar endpoint

Semua endpoint selain `/health` memerlukan header `X-API-Key`. Setiap request dan respons memuat `contract_version: "1"`.
Format error: `{"error": {"code": "...", "message": "..."}}`.

| Method | Path | Fungsi | Versi |
|---|---|---|---|
| GET | `/health` | Cek hidup dan model aktif | - |
| POST | `/v1/forecast` | Prediksi dan rekomendasi per produk | `lightgbm-v1` (cadangan `baseline-mean7-v0`), `rule-round-v1` |
| POST | `/v1/explanations` | Penjelasan rekomendasi | Gemini |
| POST | `/v1/assistant/chat` | AI Assistant: RAG + intent + guardrails | `asisten-v2` |

Contoh respons `/v1/forecast` (data asli, target 1 November 2026):

```json
{"contract_version": "1", "target_date": "2026-11-01", "model_version": "lightgbm-v1",
 "recommendation_rule_version": "rule-round-v1",
 "items": [
   {"product_id": "1111…", "predicted_demand": 2.64, "recommended_quantity": 3, "predicted_lower": null, "predicted_upper": null},
   {"product_id": "2222…", "predicted_demand": 0.05, "recommended_quantity": 0, "predicted_lower": null, "predicted_upper": null},
   {"product_id": "3333…", "predicted_demand": 0.58, "recommended_quantity": 1, "predicted_lower": null, "predicted_upper": null}]}
```

Contoh `/v1/assistant/chat`:

```json
// request
{"contract_version": "1", "message": "Format pesanan lewat WhatsApp gimana?"}
// respons (diringkas)
{"contract_version": "1", "answer": "Format pesan WhatsApp untuk pelanggan berisi ...", "intent": "system_guide",
 "sources": [{"title": "SOP Pesanan: Prosedur Penerimaan Pesanan > Pesanan melalui WhatsApp", "type": "panduan"}],
 "navigation": {"route": "/panduan", "label": "Buka Panduan"}}
```

Validasi sesuai kontrak: tanggal, timezone, UUID, bilangan bulat ≥ 0, `end_date < target_date`, `sale_date` di dalam window, produk
atau history duplikat. Skema salah → 422, salah isi → 400.

## 11. Cara penggunaan

**Menjalankan di laptop (PowerShell, dari folder utama repo):**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env      # lalu isi AE_API_KEY dan GEMINI_API_KEY
.\.venv\Scripts\python -m uvicorn app.main:app --port 7860
```

Buka http://localhost:7860/docs → **Authorize** → isi `AE_API_KEY` → pilih endpoint → **Try it out** → **Execute**.

**Variabel lingkungan:** `AE_API_KEY` (wajib), `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-3.5-flash-lite`), `GEMINI_TIMEOUT_S`
(default 15), `AE_MODEL` (`lightgbm` atau `baseline`), `GEMINI_EMBED_MODEL` (default `gemini-embedding-001`), `GEMINI_EMBED_TIMEOUT_S`
(default 5). Rahasia hanya di `.env` lokal atau Environment Variables di Render, tidak pernah di kode atau commit.

## 12. Deploy di Render (Free Web Service)

Project Plan menulis Hugging Face Spaces, tetapi sejak 2026 Space Docker/Gradio di Hugging Face hanya untuk paket berbayar.
Karena itu dipakai **Render**, pilihan pengganti yang tercantum di Project Plan (hlm. 21). Setiap push ke `main` otomatis di-deploy ulang.

| Pengaturan | Nilai |
|---|---|
| Runtime / Language | Python 3 (versi dari `.python-version`) |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| Instance Type | Free |
| Health Check Path | `/health` |
| Environment Variables | `AE_API_KEY`, `GEMINI_API_KEY` (isi di dashboard Render) |

Batas free tier: tidur setelah 15 menit tanpa permintaan (bangun sekitar 1 menit), RAM 512 MB. Panggil `/health` sebelum demo.

## 13. Pengujian

- **160 tes otomatis (pytest) lulus**, meliputi:
  - kontrak (autentikasi, format error, validasi input, Swagger);
  - preprocessing tanpa kebocoran data;
  - kecocokan angka API dengan model yang dipanggil langsung;
  - aturan rekomendasi (prediksi 0, kecil, besar);
  - penjelasan (angka berubah, kuota habis, timeout, API key salah);
  - AI Assistant (injeksi dan luar konteks ditolak, navigasi hanya dari daftar rute, angka karangan ditolak, pencarian hybrid,
    embedding gagal tetap menjawab).
- **Uji Gemini asli:** penjelasan 4/4 lulus; AI Assistant v2 24/24 pertanyaan di luar konteks ditolak dan 12/13 jawaban relevan.
- **Uji di layanan online (9 Desember 2026):** `/health` → `asisten-v2`; `/v1/forecast` 200; pertanyaan SOP dijawab dengan sumber
  PDF SOP; uji kontrak back-end 9/9 lulus (sebelum penggabungan RAG).

## 14. Keterbatasan

- Data hanya Juni–Oktober 2026 (130 hari buka); Nugget dan Cake didominasi hari tanpa penjualan.
- Belum ada data produksi harian, sehingga model belajar dari penjualan saja.
- Rekomendasi belum memperhitungkan pesanan pre-order yang sudah masuk.
- Rentang prediksi (`predicted_lower`/`upper`) belum diisi (`null`, diizinkan kontrak).
- AI Assistant: data intent masih kecil (243 kalimat, buatan tim); set uji guardrails dan retrieval juga kecil. Riwayat percakapan dan
  query rewrite dari RAG Puterayasa tidak dibawa karena kontrak v1.4 stateless.

## 15. Kontributor AI Engineer

- **Vinto Dhammanda Suryanto Wijaya:** preprocessing, baseline, pelatihan dan perbandingan model, aturan rekomendasi, layanan FastAPI,
  penjelasan Gemini, AI Assistant (intent, guardrails, RAG), penggabungan RAG versi ringan, deploy Render.
- **I Gede Puterayasa:** RAG awal (parsing dan chunking PDF SOP, hybrid search BM25 + RRF, reranker, evaluasi retrieval). Riwayat
  commit-nya ada di folder `eksperimen/rag-bge-m3/`.
