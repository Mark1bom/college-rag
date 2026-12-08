"""Primary -> fallback. Провайдеры вызываются последовательно, не параллельно."""
from __future__ import annotations

import logging

from app.config import Settings
from app.errors import AppError
from app.llm.base import LLMError, LLMProvider, ProviderUnavailable
from app.llm.groq_provider import GroqProvider
from app.llm.ollama_provider import OllamaCloudProvider
from app.llm.openrouter_provider import OpenRouterProvider

log = logging.getLogger("app.llm")
PROVIDER_NAMES = ("groq", "openrouter", "ollama")


def build_provider(name: str, s: Settings, model_override: str | None = None) -> LLMProvider:
    if name == "groq":
        return GroqProvider(s.groq_api_key, model_override or s.groq_model, s.llm_timeout)
    if name == "openrouter":
        return OpenRouterProvider(s.openrouter_api_key, model_override or s.openrouter_model,
                                  s.llm_timeout, free_mode=s.free_mode)
    if name == "ollama":
        return OllamaCloudProvider(s.ollama_api_key, model_override or s.ollama_model,
                                   s.llm_timeout, base_url=s.ollama_base_url)
    raise AppError(f"Неизвестный LLM-провайдер: «{name}». Допустимо: {', '.join(PROVIDER_NAMES)}.")


class LLMRouter:
    def __init__(self, providers: list[LLMProvider]):
        self.providers = providers
        self.last_provider = ""
        self.last_model = ""

    def generate(self, messages: list[dict], **kwargs) -> str:
        errors: list[str] = []
        for provider in self.providers:
            try:
                text = provider.generate(messages, **kwargs)
                self.last_provider, self.last_model = provider.name, provider.model
                return text
            except ProviderUnavailable as exc:
                log.warning("LLM %s недоступен, пробуем fallback: %s", provider.name, exc)
                errors.append(str(exc))
            except LLMError as exc:  # ошибка запроса: fallback не поможет
                log.error("LLM %s: %s", provider.name, exc)
                raise AppError("LLM отклонила запрос. Попробуйте переформулировать вопрос.") from exc
        raise AppError("Не удалось получить ответ от LLM. " + " | ".join(errors))


def build_router(s: Settings, primary: str | None = None, fallback: str | None = None,
                 model_override: str | None = None) -> LLMRouter:
    primary = (primary or s.llm_primary).lower()
    fallback = (s.llm_fallback if fallback is None else fallback).lower()
    providers = [build_provider(primary, s, model_override)]
    if fallback and fallback != primary:
        providers.append(build_provider(fallback, s))
    return LLMRouter(providers)
