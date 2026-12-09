"""Base LLM provider abstraction + factory.

All providers expose one simple method: chat(prompt) -> str
"""

import time
from abc import ABC, abstractmethod

from app.logging_config import get_logger

logger = get_logger(__name__)


class LLMError(Exception):
    """Generic, user-presentable LLM error."""


class LLMRateLimitError(LLMError):
    """Provider rate limit exceeded (free tier)."""


class BaseLLMProvider(ABC):
    name: str = "base"
    default_model: str = ""
    _requires_api_key: bool = True

    def __init__(self, api_key: str, model: str, temperature: float = 0.2):
        self.api_key = api_key
        self.model = model or self.default_model
        self.temperature = temperature

    @abstractmethod
    def _complete(self, prompt: str) -> str:
        """Provider-specific single-turn completion. Must return text."""

    def chat(self, prompt: str) -> str:
        """Call the provider with timing/logging. Raises LLMError on failure."""
        if self._requires_api_key and not self.api_key:
            raise LLMError(
                f"API key for provider '{self.name}' is not set. "
                "Add it to the .env file."
            )
        start = time.monotonic()
        logger.info("LLM request started: provider=%s model=%s prompt_chars=%d",
                    self.name, self.model, len(prompt))
        try:
            text = self._complete(prompt)
        except LLMError:
            raise
        except Exception as exc:  # network/timeout/auth errors from SDKs
            elapsed = time.monotonic() - start
            logger.error("LLM request failed after %.2fs: %s: %s",
                         elapsed, type(exc).__name__, str(exc)[:300])
            raise LLMError(self._friendly_error(exc)) from exc
        elapsed = time.monotonic() - start
        logger.info("LLM response received: provider=%s elapsed=%.2fs response_chars=%d",
                    self.name, elapsed, len(text or ""))
        if not text or not text.strip():
            raise LLMError("Модель вернула пустой ответ. Попробуйте ещё раз.")
        return text.strip()

    @staticmethod
    def _friendly_error(exc: Exception) -> str:
        s = f"{type(exc).__name__}: {exc}"
        low = s.lower()
        if "rate limit" in low or "429" in low:
            return ("Превышен лимит запросов (rate limit) провайдера. "
                    "Бесплатный тариф ограничен — подождите немного и попробуйте снова.")
        if "timeout" in low or "timed out" in low:
            return "Таймаут запроса к LLM. Проверьте интернет и попробуйте ещё раз."
        if "authenticationerror" in low or "401" in low or "invalid api key" in low:
            return ("Неверный API-ключ. Проверьте значение ключа в файле .env "
                    "для выбранного провайдера.")
        if "connection" in low or "network" in low or "unreachable" in low:
            return "Ошибка сети при обращении к LLM. Проверьте подключение к интернету."
        return ("Не удалось получить ответ от LLM.\n"
                "Проверьте API-ключ и доступность выбранного провайдера.")


def get_provider(provider_name: str, settings, temperature: float | None = None) -> BaseLLMProvider:
    """Factory: build a provider instance by name
    ('groq' / 'openrouter' / 'ollama' / 'ollama-local')."""
    from app.llm.groq_provider import GroqProvider
    from app.llm.openrouter_provider import OpenRouterProvider
    from app.llm.ollama_provider import OllamaProvider
    from app.llm.ollama_local_provider import OllamaLocalProvider

    name = (provider_name or "").strip().lower()
    temp = settings.temperature if temperature is None else temperature

    if name == "groq":
        return GroqProvider(settings.groq_api_key, settings.groq_model, temp)
    if name == "openrouter":
        return OpenRouterProvider(settings.openrouter_api_key, settings.openrouter_model, temp)
    if name == "ollama":
        return OllamaProvider(settings.ollama_api_key, settings.ollama_model, temp)
    if name == "ollama-local":
        # Local Ollama needs no real API key — skip the key check entirely.
        provider = OllamaLocalProvider("", settings.ollama_local_model, temp,
                                       base_url=settings.ollama_local_base_url)
        provider._requires_api_key = False
        return provider
    raise LLMError(f"Неизвестный LLM-провайдер: {provider_name!r}")
