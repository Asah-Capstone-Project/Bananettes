"""Layanan AI BanaPlan (AE) - FastAPI, mengikuti Kontrak API v1.2 bagian 5.

Jalankan lokal (dari folder ae/service):
    ..\\.venv\\Scripts\\python -m uvicorn app.main:app --reload --port 7860
Swagger: http://localhost:7860/docs
"""
from __future__ import annotations

import logging
import os
import secrets
import time
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request, Response, Security
from fastapi.responses import RedirectResponse
from fastapi.security import APIKeyHeader

# Lokal: baca service/.env. Di Hugging Face file ini tidak ada; secret Space dipakai langsung.
# override=False: variabel yang sudah diset di sistem tidak ditimpa.
load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=False)

from . import asisten
from . import forecast as fc
from .errors import AEError, pasang_handler
from .explain import buat_penjelasan
from .schemas import (ChatRequest, ChatResponse, ErrorBody, ExplanationRequest, ExplanationResponse,
                      ForecastRequest, ForecastResponse)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("ae")

ERR = {"model": ErrorBody, "description": 'Format: {"error": {"code": "...", "message": "..."}}'}

app = FastAPI(
    title="BanaPlan AI Service",
    version="0.2.0",
    description=("Layanan forecast, penjelasan, dan AI Assistant untuk Back-end BanaPlan. "
                 "Kontrak API v1.2, contract_version \"1\"."),
)
pasang_handler(app)

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="Sama dengan secret AE_API_KEY di Space dan Render")


def wajib_api_key(kunci: str | None = Security(_api_key_header)) -> None:
    benar = os.getenv("AE_API_KEY", "")
    if not benar:
        # Fail closed: tanpa secret, semua endpoint terlindungi ditolak.
        raise AEError(503, "AE_NOT_CONFIGURED", "AE_API_KEY belum diset di layanan AI")
    if not kunci or not secrets.compare_digest(kunci.encode(), benar.encode()):
        raise AEError(401, "UNAUTHORIZED", "X-API-Key tidak valid")


@app.middleware("http")
async def catat_request(request: Request, call_next):
    rid = request.headers.get("x-request-id", "-")
    mulai = time.perf_counter()
    resp = await call_next(request)
    if rid != "-":
        resp.headers["X-Request-Id"] = rid
    log.info("%s %s -> %s %.0fms request_id=%s", request.method, request.url.path,
             resp.status_code, (time.perf_counter() - mulai) * 1000, rid)
    return resp


@app.get("/", include_in_schema=False)
def beranda():
    """Alamat utama diarahkan ke dokumentasi Swagger supaya tidak kosong saat dibuka di browser."""
    return RedirectResponse(url="/docs")


@app.get("/health", tags=["sistem"], summary="Pemanasan dan cek hidup (tanpa API key)")
def health():
    return {
        "status": "ok",
        "contract_version": "1",
        "model_version": fc.versi_aktif(),
        "recommendation_rule_version": fc.RULE_VERSION,
        "assistant_version": asisten.versi(),
    }


@app.post(
    "/v1/forecast",
    response_model=ForecastResponse,
    tags=["forecast"],
    summary="Prediksi permintaan dan rekomendasi produksi (Wajib)",
    dependencies=[Depends(wajib_api_key)],
    responses={400: ERR, 401: ERR, 422: ERR, 500: ERR},
)
def post_forecast(req: ForecastRequest) -> ForecastResponse:
    return fc.jalankan_forecast(req)


@app.post(
    "/v1/explanations",
    response_model=ExplanationResponse,
    tags=["penjelasan"],
    summary="Penjelasan rekomendasi dari Gemini, angka tidak diubah (Wajib)",
    dependencies=[Depends(wajib_api_key)],
    responses={401: ERR, 422: ERR, 429: ERR, 502: ERR, 503: ERR, 504: ERR},
)
async def post_explanations(req: ExplanationRequest) -> ExplanationResponse:
    teks = await buat_penjelasan(req)
    return ExplanationResponse(explanation=teks, generator="gemini")


@app.post(
    "/v1/assistant/chat",
    response_model=ChatResponse,
    tags=["asisten"],
    summary="AI Assistant: RAG dokumen Bananettes + intent + guardrails (Tambahan)",
    description=(
        "Menjawab pertanyaan pemilik dari dokumen internal Bananettes (RAG) dan `context` dari Back-end. "
        "Pertanyaan di luar konteks ditolak sopan dengan respons 200 dan intent `other`. "
        "`navigation.route` selalu salah satu rute di daftar rute aplikasi, atau null. "
        "Header respons `X-Assistant-Guardrail` berisi jenis penolakan (untuk pemantauan)."),
    dependencies=[Depends(wajib_api_key)],
    responses={401: ERR, 422: ERR, 429: ERR, 502: ERR, 503: ERR, 504: ERR},
)
async def post_chat(req: ChatRequest, response: Response) -> ChatResponse:
    hasil = await asisten.jawab(req)
    if hasil._guardrail:
        response.headers["X-Assistant-Guardrail"] = hasil._guardrail
    return hasil
