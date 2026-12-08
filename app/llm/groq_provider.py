"""Groq provider (uses official `groq` SDK)."""

from groq import Groq

from app.llm.base import BaseLLMProvider


class GroqProvider(BaseLLMProvider):
    name = "groq"
    default_model = "llama-3.3-70b-versatile"

    def _complete(self, prompt: str) -> str:
        client = Groq(api_key=self.api_key)
        resp = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""
