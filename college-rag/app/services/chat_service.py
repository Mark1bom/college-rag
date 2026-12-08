from __future__ import annotations

import logging

from app.config import Settings
from app.database.repository import Repository
from app.llm.router import build_router
from app.rag.bm25 import BM25Encoder
from app.rag.embeddings import get_embedding_provider
from app.rag.hybrid_search import HybridSearcher
from app.rag.pipeline import QueryOptions, RAGPipeline, RAGResult
from app.rag.qdrant_store import QdrantStore
from app.rag.reranker import get_reranker
from app.services.validation import validate_query

log = logging.getLogger("app.chat")


def build_components(s: Settings):
    store = QdrantStore(s.qdrant_url, s.qdrant_api_key, s.qdrant_collection, s.embedding_dim,
                        cloud_inference=s.embedding_provider == "qdrant_inference")
    embedder = get_embedding_provider(s)
    bm25 = BM25Encoder("russian")
    searcher = HybridSearcher(store, embedder, bm25, rrf_k=s.rrf_k)
    reranker = get_reranker(s.reranker, s.reranker_model)
    return store, embedder, bm25, searcher, reranker


class ChatService:
    def __init__(self, settings: Settings, pipeline: RAGPipeline, repo: Repository):
        self.settings, self.pipeline, self.repo = settings, pipeline, repo

    @classmethod
    def create(cls, s: Settings) -> "ChatService":
        store, _, _, searcher, reranker = build_components(s)
        factory = lambda o: build_router(s, o.provider, o.fallback, o.model)  # noqa: E731
        return cls(s, RAGPipeline(searcher, reranker, factory, store), Repository(s.db_path))

    def default_options(self) -> QueryOptions:
        s = self.settings
        return QueryOptions(s.top_k, s.rerank_top_k, s.similarity_threshold)

    def ask(self, question: str, opts: QueryOptions) -> RAGResult:
        q = validate_query(question, self.settings.max_query_chars)
        result = self.pipeline.answer(q, opts)
        try:  # сбой SQLite не должен ломать ответ
            self.repo.add_chat(q, result.answer, result.sources)
            self.repo.add_query(q, opts.category or "", result.answered, result.provider, result.model,
                                result.timings.get("total_ms", 0.0))
        except Exception:
            log.exception("не удалось сохранить историю")
        return result
