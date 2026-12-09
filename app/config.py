"""Application configuration loaded from environment variables (.env)."""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

VALID_PROVIDERS = ("groq", "openrouter", "ollama", "ollama-local")


@dataclass
class Settings:
    """Simple settings container (no frameworks, plain env vars)."""

    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "groq").strip().lower()
    )
    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", "").strip())
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip())
    openrouter_api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", "").strip())
    openrouter_model: str = field(default_factory=lambda: os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct").strip())
    ollama_api_key: str = field(default_factory=lambda: os.getenv("OLLAMA_API_KEY", "").strip())
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "gpt-oss:120b").strip())
    ollama_local_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_LOCAL_BASE_URL", "http://localhost:11434/v1").strip())
    ollama_local_model: str = field(default_factory=lambda: os.getenv("OLLAMA_LOCAL_MODEL", "llama3.1").strip())
    temperature: float = field(default_factory=lambda: _float_env("TEMPERATURE", 0.2))
    max_input_chars: int = field(default_factory=lambda: int(_float_env("MAX_INPUT_CHARS", 30000)))
    database_path: str = field(default_factory=lambda: os.getenv("DATABASE_PATH", "data/resume_tailor.db").strip())
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").strip().upper())


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except ValueError:
        return default


def get_settings() -> Settings:
    """Return settings instance (re-reads env each call — cheap and simple)."""
    return Settings()
