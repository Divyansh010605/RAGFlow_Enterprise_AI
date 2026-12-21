from app import rag
from app.colpali import index_pdf_pages_colpali, search_colpali


def test_colpali_skips_gracefully_without_gpu(monkeypatch):
    monkeypatch.setattr("app.colpali.has_gpu", lambda: False)
    assert index_pdf_pages_colpali("u1", "d1", "doc.pdf", b"%PDF", enabled=True) is False
    assert search_colpali("chart revenue", "u1", enabled=True) == []


def test_colpali_visual_hits_merge_via_rrf(monkeypatch):
    visual_hit = {
        "chunk_id": "vis-1",
        "document_id": "doc-vis",
        "filename": "deck.pdf",
        "ordinal": 0,
        "text": "Visual chart shows Q3 revenue peak.",
        "score": 0.92,
    }
    monkeypatch.setattr(rag, "search_colpali", lambda q, u, limit=10: [visual_hit])
    monkeypatch.setattr(rag, "search_qdrant", lambda q, u, limit=10: [])
    monkeypatch.setattr(rag, "_sparse_search", lambda q, u, limit=10: [])
    monkeypatch.setattr(rag, "_expand_neighbors", lambda res, u: res)

    results = rag.search("Q3 revenue chart", "u1", limit=3)
    assert len(results) == 1
    assert results[0]["chunk_id"] == "vis-1"
