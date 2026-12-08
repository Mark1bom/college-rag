import pytest

from app.errors import AppError
from app.rag.hybrid_search import HybridSearcher
from app.rag.pipeline import QueryOptions, RAGPipeline
from app.rag.prompt import NO_ANSWER
from app.rag.reranker import NoopReranker
from app.rag.types import Candidate, SparseVec


def cand(i, dense=None, page=1):
    return Candidate(id=i, text=f"текст {i}", dense_score=dense,
                     payload={"chunk_id": i, "document_title": f"Док {i}", "filename": f"{i}.pdf", "page": page})


class FakeStore:
    def __init__(self, dense, sparse, count=5):
        self._d, self._s, self._n = dense, sparse, count
        self.last_category = "unset"

    def search_dense(self, vec, limit, category=None):
        self.last_category = category
        return self._d[:limit]

    def search_sparse(self, sv, limit, category=None):
        return self._s[:limit]

    def count(self):
        return self._n


class FakeEmbedder:
    def embed_query(self, q):
        return [0.1, 0.2]


class FakeBM25:
    def embed_query(self, q):
        return SparseVec([1], [1.0])


class BoomRouter:
    last_provider = last_model = ""

    def generate(self, messages, **kw):
        raise AssertionError("LLM не должна вызываться")


class OkRouter:
    last_provider, last_model = "fake", "m"

    def generate(self, messages, **kw):
        return "Практика начинается по графику [1]."


def make(dense, sparse, router, count=5):
    store = FakeStore(dense, sparse, count)
    searcher = HybridSearcher(store, FakeEmbedder(), FakeBM25(), rrf_k=60)
    return RAGPipeline(searcher, NoopReranker(), lambda o: router, store), store


def test_hybrid_merges_both_sources():
    p, _ = make([cand("a", 0.9), cand("b", 0.8)], [cand("b"), cand("c")], OkRouter())
    hr = p.searcher.search("вопрос", 10)
    assert [x.id for x in hr.fused][0] == "b" and {x.id for x in hr.fused} == {"a", "b", "c"}
    assert {"embedding_ms", "dense_search_ms", "bm25_search_ms", "fusion_ms"} <= set(hr.timings)


def test_filter_passed_to_store():
    p, store = make([cand("a", 0.9)], [], OkRouter())
    p.searcher.search("q", 5, category="practice")
    assert store.last_category == "practice"


def test_low_relevance_skips_llm():
    p, _ = make([cand("a", 0.10)], [cand("a")], BoomRouter())
    res = p.answer("Какой будет курс доллара в 2030 году?", QueryOptions(threshold=0.35))
    assert not res.answered and res.answer == NO_ANSWER and res.sources == []


def test_answer_with_citations():
    p, _ = make([cand("a", 0.9, page=14)], [cand("a")], OkRouter())
    res = p.answer("Когда практика?", QueryOptions(threshold=0.35))
    assert res.answered and "Источники:" in res.answer and "стр. 14" in res.answer
    assert res.sources[0]["page"] == 14 and res.provider == "fake"


def test_empty_index_message():
    p, _ = make([], [], BoomRouter(), count=0)
    with pytest.raises(AppError) as e:
        p.answer("вопрос", QueryOptions())
    assert "ingest" in e.value.user_message


def test_qdrant_down_gives_friendly_error():
    p, store = make([], [], BoomRouter())
    store.search_dense = lambda *a, **k: (_ for _ in ()).throw(ConnectionError("down"))
    with pytest.raises(AppError):
        p.answer("вопрос", QueryOptions())
