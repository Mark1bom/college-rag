"""Reciprocal Rank Fusion: score(d) = sum_i 1 / (k + rank_i(d))."""
from __future__ import annotations

from app.rag.types import Candidate


def rrf_fuse(rankings: dict[str, list[Candidate]], k: int = 60, limit: int | None = None) -> list[Candidate]:
    if k <= 0:
        raise ValueError("RRF_K должен быть > 0")
    fused: dict[str, Candidate] = {}
    for source, items in rankings.items():
        for rank, cand in enumerate(items, start=1):
            f = fused.get(cand.id)
            if f is None:
                f = Candidate(id=cand.id, text=cand.text, payload=cand.payload)
                fused[f.id] = f
            f.score += 1.0 / (k + rank)
            f.ranks[source] = rank
            if cand.dense_score is not None:
                f.dense_score = cand.dense_score
    out = sorted(fused.values(), key=lambda c: (-c.score, c.id))
    return out[:limit] if limit else out
