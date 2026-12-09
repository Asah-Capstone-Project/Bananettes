# Pembungkus Gemini API.

import logging
import time

from google import genai
from google.genai import errors, types

from . import config

log = logging.getLogger(__name__)

class LLMError(RuntimeError):
    """Gagal memanggil Gemini (kunci salah, kuota habis, jaringan, respons kosong, dll.)."""

_client = None

def _get_client():
    global _client
    if _client is None:
        if not config.GEMINI_API_KEY:
            raise LLMError("GEMINI_API_KEY belum diisi. Tambahkan ke file .env atau environment server.")
        _client = genai.Client(api_key=config.GEMINI_API_KEY)
    return _client

def _konversi(messages):
    sistem, contents = [], []
    for m in messages:
        if m["role"] == "system":
            sistem.append(m["content"])
        else:
            role = "user" if m["role"] == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=m["content"])]))
    return ("\n\n".join(sistem) or None), contents


def _buat_config(sistem, max_new_tokens, pakai_thinking: bool):
    kwargs = dict(system_instruction=sistem, max_output_tokens=max_new_tokens)
    if pakai_thinking and config.GEMINI_THINKING_LEVEL:
        try:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=config.GEMINI_THINKING_LEVEL)
        except Exception as e:
            log.warning("thinking_level tidak dapat dipakai (%s), dikirim tanpa pengaturan thinking.", e)
    return types.GenerateContentConfig(**kwargs)

def llm_generate(messages, max_new_tokens: int = config.MAX_NEW_TOKENS, model: str | None = None) -> str:
    model = model or config.GEMINI_MODEL
    sistem, contents = _konversi(messages)
    client = _get_client()

    pakai_thinking = True
    percobaan = 0
    while True:
        try:
            resp = client.models.generate_content(
                model=model, contents=contents, config=_buat_config(sistem, max_new_tokens, pakai_thinking))
            break
        except errors.APIError as e:
            kode = getattr(e, "code", None)
            pesan = str(getattr(e, "message", "") or e)

            if kode == 400 and pakai_thinking and "think" in pesan.lower():
                log.warning("Model %s menolak pengaturan thinking, mengulang tanpa itu.", model)
                pakai_thinking = False
                continue
            if kode in (429, 500, 503, 504) and percobaan < config.GEMINI_MAX_RETRY:
                percobaan += 1
                log.warning("Gemini error %s, mencoba ulang (%d/%d)", kode, percobaan, config.GEMINI_MAX_RETRY)
                time.sleep(2 ** percobaan)
                continue
            raise LLMError(f"Gemini error {kode}: {pesan[:300]}") from e
        except Exception as e:
            if percobaan < config.GEMINI_MAX_RETRY:
                percobaan += 1
                log.warning("Gagal menghubungi Gemini (%s), mencoba ulang (%d/%d)", e, percobaan, config.GEMINI_MAX_RETRY)
                time.sleep(2 ** percobaan)
                continue
            raise LLMError(f"Gagal menghubungi Gemini: {e}") from e

    teks = (resp.text or "").strip()
    if not teks:
        alasan = None
        try:
            alasan = resp.candidates[0].finish_reason
        except Exception:
            pass
        raise LLMError(f"Gemini mengembalikan respons kosong (finish_reason={alasan}).")
    return teks