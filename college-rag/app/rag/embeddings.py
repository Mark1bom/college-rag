"""EmbeddingProvider: локальный FastEmbed или Qdrant Cloud Inference."""
from __future__ import annotations

from app.config import Settings
from app.rag.types import InferenceDoc


class EmbeddingProvider:
    dim = 384

    def embed_documents(self, texts: list[str]) -> list:
        raise NotImplementedError

    def embed_query(self, query: str):
        raise NotImplementedError


def _prefix(model: str, kind: str, text: str) -> str:
    # E5-модели обучены с префиксами "query: " / "passage: "
    return f"{kind}: {text}" if "e5" in model.lower() else text


class FastEmbedProvider(EmbeddingProvider):
    """Локально, без ключа. Модель скачивается с Hugging Face при первом запуске."""

    def __init__(self, model_name: str, dim: int = 384):
        self.model_name, self.dim, self._model = model_name, dim, None

    def _get(self):
        if self._model is None:
            from fastembed import TextEmbedding
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_documents(self, texts):
        data = [_prefix(self.model_name, "passage", t) for t in texts]
        return [v.tolist() for v in self._get().embed(data)]

    def embed_query(self, query):
        return next(iter(self._get().embed([_prefix(self.model_name, "query", query)]))).tolist()


class QdrantInferenceProvider(EmbeddingProvider):
    """Вектор считает сам Qdrant Cloud (QdrantClient(cloud_inference=True))."""

    def __init__(self, model_name: str, dim: int = 384):
        self.model_name, self.dim = model_name, dim

    def embed_documents(self, texts):
        return [InferenceDoc(_prefix(self.model_name, "passage", t), self.model_name) for t in texts]

    def embed_query(self, query):
        return InferenceDoc(_prefix(self.model_name, "query", query), self.model_name)


def get_embedding_provider(s: Settings) -> EmbeddingProvider:
    if s.embedding_provider == "qdrant_inference":
        return QdrantInferenceProvider(s.embedding_model, s.embedding_dim)
    return FastEmbedProvider(s.embedding_model, s.embedding_dim)
