"""Hybrid retrieval: dense + BM25 -> RRF. Каждый шаг замеряется."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from app.rag.fusion import rrf_fuse
from app.rag.text_utils import clean_whitespace, normalize_ru
from app.rag.types import Candidate

log = logging.getLogger("app.retrieval")


@dataclass
class HybridResult:
    dense: list[Candidate] = field(default_factory=list)
    bm25: list[Candidate] = field(default_factory=list)
    fused: list[Candidate] = field(default_factory=list)
    timings: dict = field(default_factory=dict)


class HybridSearcher:
    def __init__(self, store, embedder, bm25, rrf_k: int = 60):
        self.store, self.embedder, self.bm25, self.rrf_k = store, embedder, bm25, rrf_k

    def search(self, query: str, top_k: int = 20, category: str | None = None) -> HybridResult:
        t = time.perf_counter()
        dense_vec = self.embedder.embed_query(clean_whitespace(query))
        sparse_vec = self.bm25.embed_query(normalize_ru(query))
        t_emb = time.perf_counter()
        dense = self.store.search_dense(dense_vec, top_k, category)
        t_dense = time.perf_counter()
        bm25 = self.store.search_sparse(sparse_vec, top_k, category)
        t_bm25 = time.perf_counter()
        fused = rrf_fuse({"dense": dense, "bm25": bm25}, k=self.rrf_k, limit=top_k)
        t_fuse = time.perf_counter()
        timings = {
            "embedding_ms": (t_emb - t) * 1000,
            "dense_search_ms": (t_dense - t_emb) * 1000,
            "bm25_search_ms": (t_bm25 - t_dense) * 1000,
            "fusion_ms": (t_fuse - t_bm25) * 1000,
        }
        log.info("retrieval: dense=%d bm25=%d fused=%d %s", len(dense), len(bm25), len(fused),
                 {k: round(v) for k, v in timings.items()})
        return HybridResult(dense, bm25, fused, timings)
