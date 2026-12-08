from app.llm.base import OpenAICompatProvider, ProviderUnavailable


class OpenRouterProvider(OpenAICompatProvider):
    name = "openrouter"
    base_url = "https://openrouter.ai/api/v1"

    def __init__(self, api_key: str, model: str, timeout: float = 60.0, free_mode: bool = False):
        super().__init__(api_key, model, timeout)
        self.free_mode = free_mode

    def _check_config(self) -> None:
        super()._check_config()
        if self.free_mode and not (self.model == "openrouter/free" or self.model.endswith(":free")):
            raise ProviderUnavailable(
                "openrouter: FREE_MODE=true разрешает только openrouter/free или модели с суффиксом :free"
            )
