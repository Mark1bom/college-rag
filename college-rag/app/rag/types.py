from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Candidate:
    id: str
    text: str
    payload: dict
    score: float = 0.0
    ranks: dict = field(default_factory=dict)  # источник -> позиция (с 1)
    dense_score: float | None = None  # косинусная близость, если найден dense-поиском
    rerank_score: float | None = None

    def brief(self) -> dict:
        return {
            "chunk_id": self.payload.get("chunk_id"),
            "title": self.payload.get("document_title"),
            "page": self.payload.get("page"),
            "score": round(self.score, 4),
            "ranks": self.ranks,
        }


@dataclass
class InferenceDoc:
    """Текст, который Qdrant Cloud Inference векторизует на стороне сервера."""
    text: str
    model: str


@dataclass
class SparseVec:
    indices: list[int]
    values: list[float]
