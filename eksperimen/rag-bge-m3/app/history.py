# Penyimpanan riwayat percakapan per session_id.

import logging
import threading
from collections import OrderedDict

from . import config

log = logging.getLogger(__name__)

SKEMA = """
CREATE TABLE IF NOT EXISTS chat_history (
    id         BIGSERIAL PRIMARY KEY,
    session_id TEXT        NOT NULL,
    question   TEXT        NOT NULL,
    answer     TEXT        NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_chat_history_session ON chat_history (session_id, id DESC);
"""

class MemoryHistory:
    backend = "memory"

    def __init__(self, max_sesi: int = 2000, max_turn: int = 50):
        self._data: "OrderedDict[str, list[tuple[str, str]]]" = OrderedDict()
        self._lock = threading.Lock()
        self._max_sesi, self._max_turn = max_sesi, max_turn

    def ambil(self, session_id: str, n: int):
        with self._lock:
            return list(self._data.get(session_id, []))[-n:]

    def simpan(self, session_id: str, pertanyaan: str, jawaban: str):
        with self._lock:
            turns = self._data.setdefault(session_id, [])
            turns.append((pertanyaan, jawaban))
            del turns[:-self._max_turn]
            self._data.move_to_end(session_id)
            while len(self._data) > self._max_sesi:
                self._data.popitem(last=False)

    def hapus(self, session_id: str) -> int:
        with self._lock:
            return len(self._data.pop(session_id, []))

    def close(self):
        pass


class PostgresHistory:
    backend = "postgres"

    def __init__(self, dsn: str):
        from psycopg_pool import ConnectionPool
        self._pool = ConnectionPool(
            conninfo=dsn, min_size=1, max_size=4, open=False, timeout=10,
            kwargs={"autocommit": True, "prepare_threshold": None},
            check=ConnectionPool.check_connection, max_idle=300, max_lifetime=1800,
        )
        self._pool.open(wait=True, timeout=30)
        with self._pool.connection() as conn:
            conn.execute(SKEMA)

    def ambil(self, session_id: str, n: int):
        import psycopg
        try:
            with self._pool.connection() as conn:
                rows = conn.execute(
                    "SELECT question, answer FROM ("
                    "  SELECT id, question, answer FROM chat_history WHERE session_id = %s ORDER BY id DESC LIMIT %s"
                    ") t ORDER BY id", (session_id, n)).fetchall()
            return [(q, a) for q, a in rows]
        except psycopg.Error:
            log.exception("Gagal membaca riwayat dari database; lanjut tanpa riwayat.")
            return []

    def simpan(self, session_id: str, pertanyaan: str, jawaban: str):
        import psycopg
        try:
            with self._pool.connection() as conn:
                conn.execute("INSERT INTO chat_history (session_id, question, answer) VALUES (%s, %s, %s)",
                             (session_id, pertanyaan, jawaban))
        except psycopg.Error:
            log.exception("Gagal menyimpan riwayat ke database.")

    def hapus(self, session_id: str) -> int:
        import psycopg
        try:
            with self._pool.connection() as conn:
                return conn.execute("DELETE FROM chat_history WHERE session_id = %s", (session_id,)).rowcount
        except psycopg.Error:
            log.exception("Gagal menghapus riwayat dari database.")
            return 0

    def close(self):
        self._pool.close()


def buat_history_store():
    if config.DATABASE_URL:
        try:
            store = PostgresHistory(config.DATABASE_URL)
            log.info("Riwayat percakapan disimpan di PostgreSQL (Neon).")
            return store
        except Exception:
            log.exception("Tidak bisa tersambung ke database. Memakai penyimpanan memori sementara.")
    else:
        log.warning("DATABASE_URL kosong: riwayat percakapan disimpan di memori (hilang saat server restart).")
    return MemoryHistory()
