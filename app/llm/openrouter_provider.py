"""OpenRouter provider (OpenAI-compatible API via `openai` SDK)."""

from openai import OpenAI

from app.llm.base import BaseLLMProvider


class OpenRouterProvider(BaseLLMProvider):
    name = "openrouter"
    default_model = "meta-llama/llama-3.3-70b-instruct"

    BASE_URL = "https://openrouter.ai/api/v1"

    def _complete(self, prompt: str) -> str:
        client = OpenAI(api_key=self.api_key, base_url=self.BASE_URL, timeout=90)
        resp = client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content or ""
