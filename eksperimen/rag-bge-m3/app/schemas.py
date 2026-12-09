# Skema request & response API
from pydantic import BaseModel, ConfigDict, Field

from . import config

SESSION_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"

class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(..., min_length=1, max_length=config.MAX_MESSAGE_CHARS,
                         description="Pertanyaan pengguna.")
    session_id: str | None = Field(
        default=None, pattern=SESSION_PATTERN,
        description="ID sesi percakapan (8-64 karakter huruf/angka/_/-). "
                    "Kosongkan pada pesan pertama; server akan membuatkan dan mengembalikannya.")

class Source(BaseModel):
    ref: int = Field(description="Nomor sumber, cocok dengan penanda [n] di dalam jawaban.")
    document: str
    section: str
    page: str

class ChatResponse(BaseModel):
    session_id: str
    answer: str = Field(description="Jawaban. Berisi penanda sumber seperti [1].")
    sources: list[Source]
    found: bool = Field(description="False jika informasi tidak ditemukan di dokumen SOP / sapaan biasa.")
    standalone_question: str = Field(description="Pertanyaan setelah ditulis ulang (untuk debugging).")
    elapsed_seconds: float

class ResetRequest(BaseModel):
    session_id: str = Field(..., pattern=SESSION_PATTERN)

class ResetResponse(BaseModel):
    session_id: str
    deleted_turns: int

class HistoryItem(BaseModel):
    question: str
    answer: str

class HistoryResponse(BaseModel):
    session_id: str
    items: list[HistoryItem]