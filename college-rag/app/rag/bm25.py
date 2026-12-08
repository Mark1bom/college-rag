"""BM25 (qdrant/bm25 из fastembed) со стеммингом русского языка.
IDF считает Qdrant (Modifier.IDF в коллекции), здесь только TF-часть."""
from __future__ import annotations

from app.rag.types import SparseVec


class BM25Encoder:
    def __init__(self, language: str = "russian"):
        self.language, self._model = language, None

    def _get(self):
        if self._model is None:
            from fastembed.sparse.bm25 import Bm25
            self._model = Bm25("Qdrant/bm25", language=self.language)
        return self._model

    def embed_documents(self, texts: list[str]) -> list[SparseVec]:
        return [SparseVec(e.indices.tolist(), e.values.tolist()) for e in self._get().embed(texts)]

    def embed_query(self, query: str) -> SparseVec:
        e = next(iter(self._get().query_embed(query)))
        return SparseVec(e.indices.tolist(), e.values.tolist())
