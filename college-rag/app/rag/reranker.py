"""Rerank: cross-encoder пересортировывает кандидатов по связи с вопросом."""
from __future__ import annotations

import math

from app.rag.types import Candidate


class Reranker:
    def rerank(self, query: str, documents: list[Candidate], top_k: int) -> list[Candidate]:
        raise NotImplementedError


class NoopReranker(Reranker):
    """Оставляет порядок RRF (RERANKER=none или сбой модели)."""

    def rerank(self, query, documents, top_k):
        return documents[:top_k]


class LocalReranker(Reranker):
    """Локальный multilingual cross-encoder через fastembed. Ключ не нужен."""

    def __init__(self, model_name: str):
        self.model_name, self._model = model_name, None

    def _get(self):
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def rerank(self, query, documents, top_k):
        if not documents:
            return []
        scores = [float(s) for s in self._get().rerank(query, [d.text for d in documents])]
        if any(s < 0 or s > 1 for s in scores):  # логиты -> (0, 1), порядок сохраняется
            scores = [1 / (1 + math.exp(-max(min(s, 30), -30))) for s in scores]
        for doc, s in zip(documents, scores):
            doc.rerank_score = s
        ranked = sorted(documents, key=lambda d: -(d.rerank_score or 0))[:top_k]
        for d in ranked:
            d.score = d.rerank_score or 0.0
        return ranked


# OpenRouterReranker намеренно не реализован: официальный API rerank для бесплатных моделей
# не проверен (см. README, раздел «Ограничения»).


def get_reranker(kind: str, model: str) -> Reranker:
    return NoopReranker() if kind == "none" else LocalReranker(model)
