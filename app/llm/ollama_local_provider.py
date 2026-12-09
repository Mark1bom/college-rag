"""Ollama LOCAL provider — runs fully offline on your machine.

Talks to a locally running Ollama server via its OpenAI-compatible API:
    http://localhost:11434/v1  (default host, configurable via OLLAMA_LOCAL_BASE_URL)

No API key is required for local Ollama — any non-empty placeholder works.
Models must be pulled beforehand, e.g.:
    ollama pull llama3.1
    ollama pull qwen2.5-coder:7b
"""

from openai import OpenAI

from app.llm.base import BaseLLMProvider


class OllamaLocalProvider(BaseLLMProvider):
    name = "ollama-local"
    default_model = "llama3.1"

    def __init__(self, api_key: str, model: str, temperature: float = 0.2,
                 base_url: str = "http://localhost:11434/v1"):
        super().__init__(api_key, model, temperature)
        self.base_url = base_url.rstrip("/") + "/"
        if not self.api_key:
            self.api_key = "ollama"  # local Ollama ignores the key, but SDK needs one

    def _complete(self, prompt: str) -> str:
        client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=300)
        resp = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""
