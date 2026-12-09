# Pemuatan model embedding & reranker (sentence-transformers).
import logging

from . import config

log = logging.getLogger(__name__)

def get_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"

def _pilih_dtype(device: str):
    import torch
    pilihan = config.TORCH_DTYPE
    peta = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    if pilihan == "auto":
        return torch.float16 if device == "cuda" else torch.float32
    if pilihan not in peta:
        log.warning("TORCH_DTYPE=%r tidak dikenal, memakai 'auto'.", pilihan)
        return torch.float16 if device == "cuda" else torch.float32
    if pilihan == "float16" and device == "cpu":
        log.warning("float16 tidak cocok untuk CPU, memakai float32.")
        return torch.float32
    return peta[pilihan]

def _muat_dengan_dtype(buat, dtype):

    # buat(model_kwargs) -> model. Memuat langsung dalam dtype yang diminta.
    import torch
    if dtype == torch.float32:
        return buat({})
    for kunci in ("torch_dtype", "dtype"):
        try:
            return buat({kunci: dtype})
        except (TypeError, ValueError):
            continue
    return buat({})

def load_embedder():
    from sentence_transformers import SentenceTransformer
    device = get_device()
    dtype = _pilih_dtype(device)
    log.info("Memuat embedding %s (device=%s, dtype=%s)", config.EMBED_NAME, device, dtype)
    embedder = _muat_dengan_dtype(
        lambda mk: SentenceTransformer(config.EMBED_NAME, device=device, model_kwargs=mk), dtype)
    embedder.max_seq_length = 512
    return embedder

def load_reranker():
    from sentence_transformers import CrossEncoder
    device = get_device()
    dtype = _pilih_dtype(device)
    log.info("Memuat reranker %s (device=%s, dtype=%s)", config.RERANK_NAME, device, dtype)
    return _muat_dengan_dtype(
        lambda mk: CrossEncoder(config.RERANK_NAME, max_length=512, device=device, model_kwargs=mk), dtype)