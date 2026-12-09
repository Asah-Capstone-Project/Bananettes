# Bananettes AI Service

Layanan AI untuk aplikasi Bananettes (Capstone Asah 2026, tim A26-CS048), sesuai Kontrak API v1.4.

| Endpoint | Keterangan |
|---|---|
| `GET /health` | Cek layanan hidup (tanpa API key) |
| `POST /v1/forecast` | Prediksi permintaan dan rekomendasi produksi per produk (LightGBM, cadangan rata-rata 7 hari) |
| `POST /v1/explanations` | Penjelasan rekomendasi dalam bahasa Indonesia (Gemini API) |
| `POST /v1/assistant/chat` | AI Assistant: jawaban dari dokumen internal Bananettes (RAG), intent, dan guardrails (Gemini API) |

Dokumentasi interaktif: `/docs`. Semua endpoint selain `/health` memerlukan header `X-API-Key`.

Model: LightGBM, dilatih pada data 2026-06-09 s/d 2026-10-31.

## Deploy di Render (Free Web Service)

| Pengaturan | Nilai |
|---|---|
| Runtime / Language | Python 3 (versi dari `.python-version`) |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `uvicorn app.main:app --host 0.0.0.0 --port $PORT` |
| Instance Type | Free |
| Health Check Path | `/health` |
| Environment Variables | `AE_API_KEY`, `GEMINI_API_KEY` (rahasia, isi di dashboard Render) |

Layanan gratis tidur setelah 15 menit tanpa permintaan; panggil `/health` sebelum demo agar menyala.

## Isi repo

| Folder | Isi | Di-deploy? |
|---|---|---|
| root (`app/`, `model/`, `requirements.txt`) | Layanan AI yang jalan di Render | Ya |
| [`eksperimen/rag-bge-m3/`](eksperimen/rag-bge-m3/) | RAG awal dari repo AI_Engineer: bge-m3 + BM25 + RRF + reranker bge-reranker-v2-m3, riwayat chat Neon | Tidak (riset) |

Render hanya menjalankan `requirements.txt` di root, jadi folder `eksperimen/` tidak ikut ter-install.

## AI Assistant: RAG gabungan

RAG di `eksperimen/rag-bge-m3/` memakai model lokal (PyTorch) yang butuh RAM sekitar 2,5 sampai 3 GB, sedangkan Render Free hanya 512 MB. Bagian yang paling berguna dipindahkan ke layanan ini dalam bentuk ringan:

| Dari eksperimen | Di layanan ini |
|---|---|
| Parsing dan chunking 3 PDF SOP | Masuk indeks AI Assistant (37 chunk SOP + 42 chunk panduan aplikasi) |
| Embedding bge-m3 | Diganti Gemini `gemini-embedding-001` (768 dimensi) lewat API, tidak memakai RAM |
| BM25 + RRF | Tetap dipakai: embedding + BM25 (stemmer Sastrawi) + TF-IDF, digabung dengan RRF |
| Reranker | Tidak dipakai (terlalu berat untuk 512 MB) |
| 16 pertanyaan uji retrieval SOP | Dipakai di evaluasi |

Kalau panggilan embedding gagal, pencarian tetap jalan dengan BM25 + TF-IDF. Pemakaian memori layanan sekitar 185 MB. Embedding memakai `GEMINI_API_KEY` yang sama, jadi tidak ada environment variable baru di Render.

Hasil uji (9 Desember 2026): 160 unit test lulus; AI Assistant menolak 24/24 pertanyaan di luar konteks dan menjawab relevan 12/13 pertanyaan uji langsung.

## Kontributor AI Engineer

- Vinto: layanan AI (forecast, penjelasan, AI Assistant), penggabungan RAG versi ringan, deploy Render.
- Puterayasa: RAG awal (parsing dan chunking SOP PDF, hybrid search BM25 + RRF, reranker, evaluasi retrieval), riwayat commit-nya ada di folder `eksperimen/rag-bge-m3/`.
