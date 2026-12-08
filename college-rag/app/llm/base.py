"""Единый интерфейс LLM-провайдеров."""
from __future__ import annotations

import logging
import time

import httpx

log = logging.getLogger("app.llm")


class LLMError(Exception):
    """Ошибка, при которой fallback не поможет (например, 400 Bad Request)."""


class ProviderUnavailable(LLMError):
    """Таймаут, 429, 5xx, сеть, неверный/отсутствующий ключ: допустим fallback."""


class LLMProvider:
    name = "base"

    def __init__(self, api_key: str, model: str, timeout: float = 60.0):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    def generate(self, messages: list[dict], **kwargs) -> str:
        raise NotImplementedError

    def _check_config(self) -> None:
        if not self.api_key:
            raise ProviderUnavailable(f"{self.name}: не задан API-ключ")
        if not self.model:
            raise ProviderUnavailable(f"{self.name}: не задана модель (переменная *_MODEL)")

    def _post_json(self, url: str, payload: dict, headers: dict) -> dict:
        t0 = time.perf_counter()
        try:
            resp = httpx.post(url, json=payload, headers=headers, timeout=self.timeout)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            log.warning("LLM %s: сеть/таймаут (%s)", self.name, type(exc).__name__)
            raise ProviderUnavailable(f"{self.name}: сеть недоступна или таймаут") from exc
        log.info("LLM request %s model=%s status=%s llm_ms=%d", self.name, self.model,
                 resp.status_code, (time.perf_counter() - t0) * 1000)
        code = resp.status_code
        if code == 429:
            raise ProviderUnavailable(f"{self.name}: превышен лимит запросов (429)")
        if code >= 500:
            raise ProviderUnavailable(f"{self.name}: сервер недоступен ({code})")
        if code in (401, 403):
            raise ProviderUnavailable(f"{self.name}: неверный API-ключ или нет доступа ({code})")
        if code >= 400:
            raise LLMError(f"{self.name}: ошибка запроса HTTP {code}: {resp.text[:200]}")
        try:
            return resp.json()
        except ValueError as exc:
            raise ProviderUnavailable(f"{self.name}: некорректный ответ сервера") from exc


class OpenAICompatProvider(LLMProvider):
    """Chat Completions в формате OpenAI (Groq и OpenRouter)."""

    base_url = ""

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    def generate(self, messages: list[dict], **kwargs) -> str:
        self._check_config()
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", 0.1),
            "max_tokens": kwargs.get("max_tokens", 1024),
        }
        data = self._post_json(f"{self.base_url}/chat/completions", payload, self._headers())
        if data.get("error"):  # OpenRouter иногда отдаёт ошибку в теле при 200
            raise ProviderUnavailable(f"{self.name}: {str(data['error'])[:150]}")
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderUnavailable(f"{self.name}: пустой ответ модели") from exc
        if not text or not text.strip():
            raise ProviderUnavailable(f"{self.name}: пустой ответ модели")
        return text.strip()
