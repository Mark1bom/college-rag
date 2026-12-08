"""Ollama Cloud provider.

Ollama exposes an OpenAI-compatible cloud endpoint:
    https://ollama.com/v1  (chat completions, auth via Bearer key)

Note: Ollama Cloud requires a paid/credits account for hosted models;
local Ollama (http://localhost:11434) remains free. This is documented
in README. Free-tier availability may change.
"""

from openai import OpenAI

from app.llm.base import BaseLLMProvider


class OllamaProvider(BaseLLMProvider):
    name = "ollama"
    default_model = "gpt-oss:120b"

    BASE_URL = "https://ollama.com/v1"

    def _complete(self, prompt: str) -> str:
        client = OpenAI(api_key=self.api_key, base_url=self.BASE_URL, timeout=120)
        resp = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""
