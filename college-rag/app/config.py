"""Конфигурация из переменных окружения (.env). Ничего не хардкодится."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DEFAULT_LOCAL_EMBEDDING = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_CLOUD_EMBEDDING = "intfloat/multilingual-e5-small"


def _s(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


def _i(name: str, default: int) -> int:
    try:
        return int(_s(name, str(default)))
    except ValueError:
        return default


def _f(name: str, default: float) -> float:
    try:
        return float(_s(name, str(default)))
    except ValueError:
        return default


def _b(name: str, default: bool) -> bool:
    return _s(name, str(default)).lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    llm_primary: str
    llm_fallback: str
    llm_timeout: float
    groq_api_key: str
    groq_model: str
    openrouter_api_key: str
    openrouter_model: str
    ollama_api_key: str
    ollama_model: str
    ollama_base_url: str
    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection: str
    embedding_provider: str
    embedding_model: str
    embedding_dim: int
    reranker: str
    reranker_model: str
    top_k: int
    rerank_top_k: int
    chunk_size: int
    chunk_overlap: int
    rrf_k: int
    similarity_threshold: float
    max_query_chars: int
    free_mode: bool
    log_level: str
    db_path: str
    root: Path = ROOT


def get_settings() -> Settings:
    provider = _s("EMBEDDING_PROVIDER", "qdrant_inference").lower()
    default_model = DEFAULT_CLOUD_EMBEDDING if provider == "qdrant_inference" else DEFAULT_LOCAL_EMBEDDING
    db_path = _s("DB_PATH", "data/college.db")
    if db_path != ":memory:" and not Path(db_path).is_absolute():
        db_path = str(ROOT / db_path)
    return Settings(
        llm_primary=_s("LLM_PRIMARY", _s("LLM_PROVIDER", "groq")).lower(),
        llm_fallback=_s("LLM_FALLBACK").lower(),
        llm_timeout=_f("LLM_TIMEOUT", 60),
        groq_api_key=_s("GROQ_API_KEY"),
        groq_model=_s("GROQ_MODEL", _s("LLM_MODEL")),
        openrouter_api_key=_s("OPENROUTER_API_KEY"),
        openrouter_model=_s("OPENROUTER_MODEL"),
        ollama_api_key=_s("OLLAMA_API_KEY"),
        ollama_model=_s("OLLAMA_MODEL"),
        ollama_base_url=_s("OLLAMA_BASE_URL", "https://ollama.com").rstrip("/"),
        qdrant_url=_s("QDRANT_URL"),
        qdrant_api_key=_s("QDRANT_API_KEY"),
        qdrant_collection=_s("QDRANT_COLLECTION", "college_documents"),
        embedding_provider=provider,
        embedding_model=_s("EMBEDDING_MODEL", default_model) or default_model,
        embedding_dim=_i("EMBEDDING_DIM", 384),
        reranker=_s("RERANKER", "local").lower(),
        reranker_model=_s("RERANKER_MODEL", "jinaai/jina-reranker-v2-base-multilingual"),
        top_k=_i("TOP_K", 20),
        rerank_top_k=_i("RERANK_TOP_K", 5),
        chunk_size=_i("CHUNK_SIZE", 800),
        chunk_overlap=_i("CHUNK_OVERLAP", 150),
        rrf_k=_i("RRF_K", 60),
        similarity_threshold=_f("SIMILARITY_THRESHOLD", 0.35),
        max_query_chars=_i("MAX_QUERY_CHARS", 1000),
        free_mode=_b("FREE_MODE", True),
        log_level=_s("LOG_LEVEL", "INFO").upper(),
        db_path=db_path,
    )
