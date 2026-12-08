import httpx
import pytest

from app.errors import AppError
from app.llm.base import LLMError, LLMProvider, ProviderUnavailable
from app.llm.groq_provider import GroqProvider
from app.llm.openrouter_provider import OpenRouterProvider
from app.llm.router import LLMRouter


class Stub(LLMProvider):
    def __init__(self, name, exc=None, text="ok"):
        super().__init__("k", "m")
        self.name, self.exc, self.text, self.calls = name, exc, text, 0

    def generate(self, messages, **kw):
        self.calls += 1
        if self.exc:
            raise self.exc
        return self.text


def test_fallback_on_unavailable():
    a, b = Stub("a", ProviderUnavailable("429")), Stub("b", text="из b")
    r = LLMRouter([a, b])
    assert r.generate([]) == "из b" and r.last_provider == "b" and a.calls == b.calls == 1


def test_no_fallback_on_request_error():
    a, b = Stub("a", LLMError("400")), Stub("b")
    with pytest.raises(AppError):
        LLMRouter([a, b]).generate([])
    assert b.calls == 0


def test_primary_ok_does_not_call_fallback():
    a, b = Stub("a"), Stub("b")
    LLMRouter([a, b]).generate([])
    assert b.calls == 0


def test_all_fail_gives_user_message():
    with pytest.raises(AppError) as e:
        LLMRouter([Stub("a", ProviderUnavailable("x")), Stub("b", ProviderUnavailable("y"))]).generate([])
    assert "LLM" in e.value.user_message


def test_http_429_and_timeout_mapped(monkeypatch):
    p = GroqProvider("key", "model")
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(429, request=httpx.Request("POST", "http://x")))
    with pytest.raises(ProviderUnavailable):
        p.generate([{"role": "user", "content": "hi"}])

    def boom(*a, **k):
        raise httpx.ReadTimeout("t")
    monkeypatch.setattr(httpx, "post", boom)
    with pytest.raises(ProviderUnavailable):
        p.generate([])


def test_missing_key_and_free_mode():
    with pytest.raises(ProviderUnavailable):
        GroqProvider("", "m").generate([])
    with pytest.raises(ProviderUnavailable):
        OpenRouterProvider("k", "some/paid-model", free_mode=True).generate([])


def test_openai_response_parsing(monkeypatch):
    body = {"choices": [{"message": {"content": " Ответ "}}]}
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(200, json=body, request=httpx.Request("POST", "http://x")))
    assert GroqProvider("k", "m").generate([]) == "Ответ"
