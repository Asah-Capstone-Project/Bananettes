# Smoke test alur lengkap TANPA mengunduh model dan TANPA memanggil Gemini.

import os
import sys
import tempfile
import zlib
from pathlib import Path

_TMP = tempfile.mkdtemp()
os.environ.update(
    DOC_DIR=f"{_TMP}/doc", STORAGE_DIR=f"{_TMP}/storage", API_KEY="rahasia", GEMINI_API_KEY="test",
    RATE_LIMIT_PER_MINUTE="100", DATABASE_URL="", ALLOWED_ORIGINS="https://contoh.vercel.app",
)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pymupdf  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import chatbot as chatbot_mod  # noqa: E402
from app import config, indexing, main  # noqa: E402
from app.history import MemoryHistory  # noqa: E402
from app.llm import LLMError  # noqa: E402
from app.retrieval import Retriever  # noqa: E402

class FakeEmbedder:
    dim = 64

    def encode(self, teks, **kw):
        out = np.zeros((len(teks), self.dim), dtype="float32")
        for r, t in enumerate(teks):
            for k in indexing.tokenisasi(t):
                out[r, zlib.crc32(k.encode()) % self.dim] += 1.0
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)

class FakeReranker:
    def predict(self, pairs, **kw):
        skor = []
        for q, t in pairs:
            tq, tt = set(indexing.tokenisasi(q)), set(indexing.tokenisasi(t))
            skor.append(len(tq & tt) / max(1, len(tq)))
        return np.array(skor)

PROMPTS_DITERIMA = []

def fake_llm(messages, max_new_tokens=0, model=None):
    PROMPTS_DITERIMA.append((model, messages))
    if model == config.GEMINI_MODEL_REWRITE:
        pertanyaan = messages[-1]["content"].split("PERTANYAAN TERAKHIR:")[-1].strip()
        return f"PERTANYAAN: {pertanyaan}\nVARIASI 1: {pertanyaan} stok\nVARIASI 2: prosedur {pertanyaan}"
    return "Production Staff memeriksa stok setiap minggu [1]."

def buat_pdf(path, judul, bagian):
    doc = pymupdf.open()
    page = doc.new_page()
    y = 80
    page.insert_text((72, y), judul, fontname="hebo", fontsize=20); y += 40
    for head, isi in bagian:
        page.insert_text((72, y), head, fontname="hebo", fontsize=14); y += 22
        for baris in isi:
            page.insert_text((95, y), baris, fontname="helv", fontsize=11); y += 16
        y += 12
    doc.save(path)

@pytest.fixture(scope="module")
def sistem():
    doc_dir = Path(os.environ["DOC_DIR"])
    doc_dir.mkdir(parents=True)
    buat_pdf(doc_dir / "SOP_-_Inventory_-_Bananettes.pdf", "SOP INVENTORY", [
        ("1. Pengecekan Stok", ["Setiap minggu Production Staff memeriksa stok bahan baku.",
                                "Hasil pemeriksaan dicatat dalam laporan inventaris."]),
        ("2. Bahan Kedaluwarsa", ["Pisahkan bahan yang rusak atau kedaluwarsa dari bahan lain.",
                                  "Laporkan kepada Owner."]),
    ])
    embedder = FakeEmbedder()
    assert indexing.ensure_index(embedder) is True
    kb = indexing.load_knowledge_base()
    retriever = Retriever(kb, embedder, FakeReranker())
    return retriever, doc_dir

@pytest.fixture()
def api(sistem, monkeypatch):
    retriever, _ = sistem
    monkeypatch.setattr(chatbot_mod, "llm_generate", fake_llm)
    main.state.bot = chatbot_mod.RAGChatbot(retriever)
    main.state.history = MemoryHistory()
    main.state.ready, main.state.error = True, None
    main.state.jumlah_chunk = len(retriever.chunks)
    PROMPTS_DITERIMA.clear()
    return TestClient(main.app)

H = {"X-API-Key": "rahasia"}

# pengujian
def test_parsing_dan_chunking(sistem):
    retriever, _ = sistem
    paths = [c["path"] for c in retriever.chunks]
    assert any("Pengecekan Stok" in p for p in paths)
    assert any("Kedaluwarsa" in p for p in paths)
    assert any("Pesanan melalui WhatsApp" in p for p in paths)       # PENGETAHUAN_TAMBAHAN ikut masuk
    chunk = next(c for c in retriever.chunks if "Pengecekan Stok" in c["path"])
    assert chunk["dokumen"] == "SOP - Inventory"                     # nama dokumen diturunkan dari nama file (logika notebook)
    assert "Production Staff memeriksa stok" in chunk["body"]

def test_retrieval_menemukan_chunk_benar(sistem):
    retriever, _ = sistem
    terpilih, _ = retriever.retrieve("Apa yang dilakukan jika ada bahan kedaluwarsa?")
    teks = " ".join(retriever.chunks[i]["body"] for i, _ in terpilih)
    assert "kedaluwarsa" in teks.lower()
    terpilih, ranked = retriever.retrieve("resep rendang enak")
    assert terpilih == []

def test_indeks_dibangun_ulang_jika_pdf_berubah(sistem):
    _, doc_dir = sistem
    assert indexing.index_up_to_date()
    buat_pdf(doc_dir / "SOP_-_Pesanan_-_Bananettes.pdf", "SOP PESANAN", [("1. Pesanan", ["Terima pesanan lewat WhatsApp."])])
    assert not indexing.index_up_to_date()
    assert indexing.ensure_index(FakeEmbedder()) is True
    assert indexing.index_up_to_date()

def test_health_loading_lalu_ready(api):
    main.state.ready = False
    assert api.get("/health").json()["status"] == "loading"
    main.state.ready = True
    assert api.get("/health").json()["status"] == "ready"

def test_chat_butuh_api_key(api):
    assert api.post("/chat", json={"message": "halo"}).status_code == 401
    assert api.post("/chat", json={"message": "halo"}, headers={"X-API-Key": "salah"}).status_code == 401

def test_chat_jawaban_sumber_dan_riwayat(api):
    r1 = api.post("/chat", json={"message": "Seminggu sekali harus ngapain soal stok?"}, headers=H)
    assert r1.status_code == 200, r1.text
    d1 = r1.json()
    assert d1["found"] is True and d1["sources"] and d1["sources"][0]["ref"] == 1
    assert "[1]" in d1["answer"] and len(d1["session_id"]) == 32
    sid = d1["session_id"]

    # pertanyaan lanjutan pada sesi yang sama -> riwayat ikut dikirim ke LLM
    PROMPTS_DITERIMA.clear()
    api.post("/chat", json={"message": "Lalu siapa yang memeriksa stok itu?", "session_id": sid}, headers=H)
    model_rewrite, msgs_rewrite = PROMPTS_DITERIMA[0]
    assert model_rewrite == config.GEMINI_MODEL_REWRITE
    assert "Seminggu sekali harus ngapain soal stok?" in msgs_rewrite[-1]["content"]
    _, msgs_jawab = PROMPTS_DITERIMA[1]
    assert [m["role"] for m in msgs_jawab] == ["system", "user", "assistant", "user"]
    assert "[1]" not in msgs_jawab[2]["content"]

    h = api.get(f"/history/{sid}", headers=H).json()
    assert len(h["items"]) == 2
    assert api.post("/reset", json={"session_id": sid}, headers=H).json()["deleted_turns"] == 2
    assert api.get(f"/history/{sid}", headers=H).json()["items"] == []

def test_smalltalk_tanpa_llm(api):
    d = api.post("/chat", json={"message": "halo"}, headers=H).json()
    assert "Asisten SOP Bananettes" in d["answer"] and d["sources"] == [] and PROMPTS_DITERIMA == []

def test_di_luar_topik_pesan_tidak_ada(api):
    d = api.post("/chat", json={"message": "resep rendang enak"}, headers=H).json()
    assert d["found"] is False and "tidak menemukan" in d["answer"]

def test_validasi_input(api):
    assert api.post("/chat", json={"message": ""}, headers=H).status_code == 422
    assert api.post("/chat", json={"message": "x" * 5000}, headers=H).status_code == 422
    assert api.post("/chat", json={"message": "halo", "session_id": "pendek"}, headers=H).status_code == 422

def test_belum_siap_503(api):
    main.state.ready = False
    r = api.post("/chat", json={"message": "halo"}, headers=H)
    assert r.status_code == 503 and r.headers["retry-after"] == "15"

def test_llm_error_jadi_502(api, monkeypatch):
    def rusak(*a, **k):
        raise LLMError("kuota habis")
    monkeypatch.setattr(chatbot_mod, "llm_generate", rusak)

    # rewrite gagal -> fallback ke pertanyaan asli; generasi gagal -> 502
    r = api.post("/chat", json={"message": "Seminggu sekali harus ngapain soal stok?"}, headers=H)
    assert r.status_code == 502

def test_rate_limit(api, monkeypatch):
    monkeypatch.setattr(main, "limiter", main.RateLimiter(2))
    sid = "sesi-uji-rate-limit"
    kode = [api.post("/chat", json={"message": "halo", "session_id": sid}, headers=H).status_code for _ in range(3)]
    assert kode == [200, 200, 429]

def test_cors_hanya_origin_yang_diizinkan(api):
    ok = api.options("/chat", headers={"Origin": "https://contoh.vercel.app", "Access-Control-Request-Method": "POST",
                                        "Access-Control-Request-Headers": "x-api-key,content-type"})
    assert ok.headers.get("access-control-allow-origin") == "https://contoh.vercel.app"
    asing = api.options("/chat", headers={"Origin": "https://jahat.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in asing.headers

def test_startup_memuat_model_di_latar_belakang(sistem, monkeypatch):
    import time
    from app import models
    monkeypatch.setattr(models, "load_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(models, "load_reranker", lambda: FakeReranker())
    main.state.ready, main.state.error, main.state.bot, main.state.history = False, None, None, None
    with TestClient(main.app) as client:                      # menjalankan lifespan
        for _ in range(100):
            if client.get("/health").json()["status"] != "loading":
                break
            time.sleep(0.1)
        d = client.get("/health").json()
        assert d["status"] == "ready", d
        assert d["history_backend"] == "memory" and d["chunks"] > 0
        monkeypatch.setattr(chatbot_mod, "llm_generate", fake_llm)
        r = client.post("/chat", json={"message": "Seminggu sekali harus ngapain soal stok?"}, headers=H)
        assert r.status_code == 200 and r.json()["found"] is True

def test_startup_gagal_dilaporkan_di_health(sistem, monkeypatch):
    from app import models

    def rusak():
        raise OSError("tidak bisa mengunduh model")
    monkeypatch.setattr(models, "load_embedder", rusak)
    main.state.ready, main.state.error, main.state.bot, main.state.history = False, None, None, None
    with TestClient(main.app) as client:
        import time
        for _ in range(100):
            if client.get("/health").json()["status"] != "loading":
                break
            time.sleep(0.1)
        assert client.get("/health").json()["status"] == "error"
        assert client.post("/chat", json={"message": "halo"}, headers=H).status_code == 503