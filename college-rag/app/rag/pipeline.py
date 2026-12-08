"""RAG pipeline: запрос -> hybrid -> rerank -> порог -> LLM -> ответ с цитатами."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from app.errors import AppError
from app.rag.hybrid_search import HybridSearcher
from app.rag.prompt import NO_ANSWER, build_messages, format_citations
from app.rag.reranker import Reranker

log = logging.getLogger("app.rag")


@dataclass
class QueryOptions:
    top_k: int = 20
    rerank_top_k: int = 5
    threshold: float = 0.35
    category: str | None = None
    provider: str | None = None
    fallback: str | None = None
    model: str | None = None


@dataclass
class RAGResult:
    question: str
    answer: str
    answered: bool
    sources: list[dict] = field(default_factory=list)
    debug: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    provider: str = ""
    model: str = ""


class RAGPipeline:
    def __init__(self, searcher: HybridSearcher, reranker: Reranker, router_factory, store=None):
        self.searcher, self.reranker, self.router_factory, self.store = searcher, reranker, router_factory, store

    @staticmethod
    def relevance(candidates) -> float | None:
        """Лучшая оценка релевантности: rerank-score, иначе косинус dense; None, если нечем судить."""
        rr = [c.rerank_score for c in candidates if c.rerank_score is not None]
        if rr:
            return max(rr)
        dn = [c.dense_score for c in candidates if c.dense_score is not None]
        return max(dn) if dn else None

    def answer(self, question: str, opts: QueryOptions) -> RAGResult:
        t0 = time.perf_counter()
        debug: dict = {"query": question}
        try:
            hr = self.searcher.search(question, opts.top_k, opts.category)
        except AppError:
            raise
        except Exception as exc:
            log.exception("поиск недоступен")
            raise AppError("Не удалось обратиться к поисковой базе (Qdrant/эмбеддинги). "
                           "Проверьте QDRANT_URL, ключ и интернет.") from exc
        timings = dict(hr.timings)
        debug.update(dense=[c.brief() for c in hr.dense], bm25=[c.brief() for c in hr.bm25],
                     fused=[c.brief() for c in hr.fused])

        if not hr.fused:
            if self.store is not None and self.store.count() == 0:
                raise AppError("Индекс пуст. Запустите: python scripts/ingest.py")
            return self._no_answer(question, debug, timings, t0)

        t = time.perf_counter()
        try:
            ranked = self.reranker.rerank(question, hr.fused, opts.rerank_top_k)
        except Exception as exc:
            log.error("rerank не сработал, используем порядок RRF: %s", exc)
            debug["rerank_error"] = str(exc)[:200]
            ranked = hr.fused[:opts.rerank_top_k]
        timings["rerank_ms"] = (time.perf_counter() - t) * 1000
        debug["reranked"] = [c.brief() for c in ranked]

        rel = self.relevance(ranked if any(c.rerank_score is not None for c in ranked) else hr.fused)
        debug["relevance"] = rel
        if rel is not None and rel < opts.threshold:
            log.info("контекст ниже порога: %.3f < %.3f, LLM не вызывается", rel, opts.threshold)
            return self._no_answer(question, debug, timings, t0)

        sources = [{
            "n": n, "title": c.payload.get("document_title", ""), "filename": c.payload.get("filename", ""),
            "page": c.payload.get("page"), "score": round(c.score, 4), "url": c.payload.get("source_url", ""),
            "text": c.text,
        } for n, c in enumerate(ranked, start=1)]
        debug["final_contexts"] = [{"n": s["n"], "title": s["title"], "page": s["page"]} for s in sources]

        router = self.router_factory(opts)
        t = time.perf_counter()
        text = router.generate(build_messages(question, ranked))
        timings["llm_ms"] = (time.perf_counter() - t) * 1000
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        log.info("answer ok provider=%s total_ms=%d", router.last_provider, timings["total_ms"])
        return RAGResult(question, f"{text}\n\n{format_citations(sources)}", True, sources, debug, timings,
                         router.last_provider, router.last_model)

    def _no_answer(self, question, debug, timings, t0) -> RAGResult:
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        return RAGResult(question, NO_ANSWER, False, [], debug, timings)
