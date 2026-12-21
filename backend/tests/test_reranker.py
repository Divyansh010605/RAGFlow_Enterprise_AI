from app import rag
from app.reranker import rerank_candidates, set_reranker


class _FakeCrossEncoder:
    """Deterministic mock reranker reversing RRF order to verify swappability."""

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        ranked = []
        for idx, item in enumerate(reversed(candidates)):
            copy = dict(item)
            copy["rerank_score"] = float(len(candidates) - idx)
            ranked.append(copy)
        return ranked[:top_k]


def test_reranker_disabled_preserves_rrf_order():
    candidates = [{"chunk_id": "1", "text": "first", "score": 0.9}, {"chunk_id": "2", "text": "second", "score": 0.5}]
    out = rerank_candidates("query", candidates, top_k=2, enabled=False)
    assert [c["chunk_id"] for c in out] == ["1", "2"]


def test_reranker_swappable_interface_reorders():
    candidates = [{"chunk_id": "1", "text": "first", "score": 0.9}, {"chunk_id": "2", "text": "second", "score": 0.5}]
    try:
        set_reranker(_FakeCrossEncoder())
        out = rerank_candidates("query", candidates, top_k=2, enabled=True)
        assert [c["chunk_id"] for c in out] == ["2", "1"]
        assert out[0]["rerank_score"] == 2.0
    finally:
        set_reranker(None)


def test_reranker_fallback_when_model_unavailable(monkeypatch):
    set_reranker(None)
    monkeypatch.setattr("app.reranker.CrossEncoderReranker._load", lambda self: None)
    candidates = [{"chunk_id": "1", "text": "a", "score": 0.9}, {"chunk_id": "2", "text": "b", "score": 0.8}]
    out = rerank_candidates("query", candidates, top_k=2, enabled=True)
    assert [c["chunk_id"] for c in out] == ["1", "2"]
    set_reranker(None)
