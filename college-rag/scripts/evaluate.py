"""Оценка retrieval (без LLM): Recall@K и MRR по data/evaluation/questions.json."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.services.chat_service import build_components  # noqa: E402

KS = (1, 3, 5)


def rank_of(expected: str, cands) -> int | None:
    for i, c in enumerate(cands, start=1):
        if c.payload.get("filename") == expected:
            return i
    return None


def report(name: str, ranks: list[int | None]) -> None:
    n = len(ranks)
    print(f"\n[{name}]")
    for k in KS:
        print(f"  Recall@{k}: {sum(1 for r in ranks if r and r <= k) / n:.2f}")
    print(f"  MRR: {sum(1 / r for r in ranks if r) / n:.3f}")


def main() -> None:
    s = get_settings()
    _, _, _, searcher, reranker = build_components(s)
    questions = json.loads((s.root / "data/evaluation/questions.json").read_text(encoding="utf-8"))
    fused_ranks, rerank_ranks = [], []
    for item in questions:
        hr = searcher.search(item["question"], s.top_k)
        fused_ranks.append(rank_of(item["expected_source"], hr.fused))
        ranked = reranker.rerank(item["question"], hr.fused, s.rerank_top_k)
        rerank_ranks.append(rank_of(item["expected_source"], ranked))
        print(f"- {item['question']} | fused rank={fused_ranks[-1]} rerank rank={rerank_ranks[-1]}")
    report("hybrid (RRF)", fused_ranks)
    report("после rerank", rerank_ranks)


if __name__ == "__main__":
    main()
