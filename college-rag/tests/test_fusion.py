import pytest

from app.rag.fusion import rrf_fuse
from app.rag.types import Candidate


def c(i):
    return Candidate(id=i, text=i, payload={})


def test_rrf_scores_and_order():
    fused = rrf_fuse({"dense": [c("a"), c("b"), c("c")], "bm25": [c("b"), c("d")]}, k=60)
    assert fused[0].id == "b"  # есть в обоих списках
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0].ranks == {"dense": 2, "bm25": 1}
    assert {x.id for x in fused} == {"a", "b", "c", "d"}


def test_k_is_parameter():
    small = rrf_fuse({"x": [c("a")]}, k=1)[0].score
    big = rrf_fuse({"x": [c("a")]}, k=100)[0].score
    assert small > big


def test_limit_and_invalid_k():
    assert len(rrf_fuse({"x": [c("a"), c("b"), c("c")]}, limit=2)) == 2
    with pytest.raises(ValueError):
        rrf_fuse({"x": [c("a")]}, k=0)
