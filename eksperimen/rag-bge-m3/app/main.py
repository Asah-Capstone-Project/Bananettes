# API chatbot RAG Bananettes (FastAPI).

import logging
import secrets
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from types import SimpleNamespace

from fastapi import Depends, FastAPI, Header, HTTPException, Path, Request
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .llm import LLMError
from .schemas import (
    SESSION_PATTERN, ChatRequest, ChatResponse, HistoryItem, HistoryResponse, ResetRequest, ResetResponse, Source,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("bananettes")

# Status global server (diisi saat startup)
state = SimpleNamespace(ready=False, error=None, bot=None, history=None, jumlah_chunk=0)

def _muat_semua():
    # Memuat riwayat DB, model, indeks, dan chatbot. Dijalankan di thread latar belakang.
    try:
        from .chatbot import RAGChatbot
        from .history import buat_history_store
        from .indexing import ensure_index, load_knowledge_base
        from .models import load_embedder, load_reranker
        from .retrieval import Retriever

        t0 = time.time()
        state.history = buat_history_store()
        embedder = load_embedder()
        ensure_index(embedder)
        kb = load_knowledge_base()
        reranker = load_reranker()
        state.bot = RAGChatbot(Retriever(kb, embedder, reranker))
        state.jumlah_chunk = len(kb.chunks)
        state.ready = True
        log.info("Chatbot siap (%.1f detik).", time.time() - t0)
    except Exception as e:
        log.exception("Gagal memuat chatbot.")
        state.error = f"{type(e).__name__}: {e}"

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not config.GEMINI_API_KEY:
        log.warning("GEMINI_API_KEY kosong! Isi di file .env / environment server.")
    if not config.API_KEY:
        log.warning("API_KEY kosong: endpoint TIDAK dilindungi. Isi API_KEY sebelum dipublikasikan.")
    threading.Thread(target=_muat_semua, name="muat-model", daemon=True).start()
    yield
    if state.history:
        state.history.close()

app = FastAPI(
    title="Bananettes Chatbot",
    description="Tanya-jawab SOP Bananettes (Inventory, Pelatihan Karyawan, Pesanan) berbasis RAG",
    version="1.0.0",
    lifespan=lifespan,
)

if config.ALLOWED_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.ALLOWED_ORIGINS,
        allow_credentials="*" not in config.ALLOWED_ORIGINS,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

# Keamanan & pembatasan
def verifikasi_api_key(x_api_key: str | None = Header(default=None)):
    if not config.API_KEY:
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, config.API_KEY):
        raise HTTPException(status_code=401, detail="API key tidak valid.")

class RateLimiter:

    # Pembatas sederhana (di memori): maksimal N permintaan per menit per kunci.
    def __init__(self, per_menit: int):
        self.per_menit = per_menit
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def boleh(self, kunci: str) -> bool:
        if self.per_menit <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            dq = self._hits[kunci]
            while dq and now - dq[0] > 60:
                dq.popleft()
            if len(dq) >= self.per_menit:
                return False
            dq.append(now)
            if len(self._hits) > 10000:
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] > 60]:
                    self._hits.pop(k, None)
            return True

limiter = RateLimiter(config.RATE_LIMIT_PER_MINUTE)

def _ip_klien(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for", "")
    return xff.split(",")[0].strip() or (request.client.host if request.client else "unknown")

def _pastikan_siap():
    if state.error:
        raise HTTPException(status_code=503, detail="Chatbot gagal dimuat. Periksa log server.")
    if not state.ready:
        raise HTTPException(status_code=503, detail="Chatbot masih dimuat, coba lagi sebentar.",
                            headers={"Retry-After": "15"})

# Endpoint
@app.get("/", include_in_schema=False)
def root():
    return {"service": "Bananettes RAG Chatbot API", "docs": "/docs", "health": "/health"}

@app.get("/health", summary="Cek status server")
def health():
    status = "error" if state.error else ("ready" if state.ready else "loading")
    return {
        "status": status,
        "chunks": state.jumlah_chunk,
        "history_backend": getattr(state.history, "backend", None),
        "llm_model": config.GEMINI_MODEL,
        "error": state.error,
    }

@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(verifikasi_api_key)],
          summary="Kirim pertanyaan ke chatbot")
def chat(req: ChatRequest, request: Request):
    _pastikan_siap()
    session_id = req.session_id or uuid.uuid4().hex
    if not limiter.boleh(req.session_id or _ip_klien(request)):
        raise HTTPException(status_code=429, detail="Terlalu banyak permintaan. Coba lagi sebentar.",
                            headers={"Retry-After": "30"})

    riwayat = state.history.ambil(session_id, config.MEMORY_TURNS)
    try:
        hasil = state.bot.jawab(req.message, riwayat)
    except LLMError:
        log.exception("Gagal memanggil LLM.")
        raise HTTPException(status_code=502, detail="Layanan AI sedang bermasalah. Coba lagi sebentar.")

    if hasil["jawaban"]:
        state.history.simpan(session_id, req.message, hasil["jawaban"])

    return ChatResponse(
        session_id=session_id,
        answer=hasil["jawaban"],
        sources=[Source(ref=s["no"], document=s["dokumen"], section=s["bagian"], page=s["halaman"])
                 for s in hasil["sumber"]],
        found=hasil["ditemukan"],
        standalone_question=hasil["mandiri"],
        elapsed_seconds=round(hasil["waktu"], 2),
    )

@app.post("/reset", response_model=ResetResponse, dependencies=[Depends(verifikasi_api_key)],
          summary="Hapus riwayat satu sesi (mulai percakapan baru)")
def reset(req: ResetRequest):
    _pastikan_siap()
    return ResetResponse(session_id=req.session_id, deleted_turns=state.history.hapus(req.session_id))

@app.get("/history/{session_id}", response_model=HistoryResponse, dependencies=[Depends(verifikasi_api_key)],
         summary="Ambil riwayat percakapan satu sesi (maks. 100 giliran terakhir)")
def history(session_id: str = Path(..., pattern=SESSION_PATTERN)):
    _pastikan_siap()
    items = [HistoryItem(question=q, answer=a) for q, a in state.history.ambil(session_id, 100)]
    return HistoryResponse(session_id=session_id, items=items)