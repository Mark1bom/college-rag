from app.llm.base import LLMProvider, ProviderUnavailable


class OllamaCloudProvider(LLMProvider):
    name = "ollama"

    def __init__(self, api_key: str, model: str, timeout: float = 60.0, base_url: str = "https://ollama.com"):
        super().__init__(api_key, model, timeout)
        self.base_url = base_url.rstrip("/")

    def generate(self, messages: list[dict], **kwargs) -> str:
        self._check_config()
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": kwargs.get("temperature", 0.1)},
        }
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        data = self._post_json(f"{self.base_url}/api/chat", payload, headers)
        text = (data.get("message") or {}).get("content", "")
        if not text.strip():
            raise ProviderUnavailable("ollama: пустой ответ модели")
        return text.strip()
