from io import BytesIO
import sys
from types import SimpleNamespace
from docx import Document
from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest
from app import colpali, enterprise, main as main_mod, parsing
from app.main import app


def _auth_headers(client: TestClient, email: str) -> dict[str, str]:
    res = client.post(
        "/api/auth/register",
        json={"name": "CovUser", "email": email, "password": "password123"},
    )
    if res.status_code == 409:
        res = client.post("/api/auth/login", json={"email": email, "password": "password123"})
    return {"Authorization": f"Bearer {res.json()['access_token']}"}


def test_legacy_parsers_docx_xlsx_and_unsupported(monkeypatch):
    # DOCX with paragraph, heading, and table
    doc = Document()
    doc.add_heading("Section One", level=1)
    doc.add_paragraph("Enterprise policy paragraph.")
    tbl = doc.add_table(rows=2, cols=2)
    tbl.rows[0].cells[0].text = "Region"
    tbl.rows[0].cells[1].text = "Revenue"
    tbl.rows[1].cells[0].text = "North"
    tbl.rows[1].cells[1].text = "82000"
    buf = BytesIO()
    doc.save(buf)
    blocks = parsing.parse_document("policy.docx", buf.getvalue(), enable_docling=False)
    assert any(b["kind"] == "table" and "82000" in b["text"] for b in blocks)
    assert any(b["section_path"] == "Section One" for b in blocks)

    # XLSX workbook via mocked openpyxl.load_workbook (avoids sandbox temp-file issues)
    fake_sheet = SimpleNamespace(
        title="Sales",
        iter_rows=lambda values_only=True: [("Region", "Revenue"), ("South", 94000)],
    )
    fake_wb = SimpleNamespace(worksheets=[fake_sheet])
    monkeypatch.setitem(sys.modules, "openpyxl", SimpleNamespace(load_workbook=lambda *a, **kw: fake_wb))
    xblocks = parsing.parse_document("sales.xlsx", b"PK-fake-xlsx", enable_docling=False)
    assert xblocks and "94000" in xblocks[0]["text"]

    # PDF via mocked pypdf.PdfReader
    fake_pdf = SimpleNamespace(pages=[SimpleNamespace(extract_text=lambda: "Page 1 PDF text.")])
    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=lambda *a, **kw: fake_pdf))
    pblocks = parsing.parse_document("report.pdf", b"%PDF-fake", enable_docling=False)
    assert pblocks and pblocks[0]["page"] == 1

    # Unsupported extension -> HTTP 415
    with pytest.raises(HTTPException) as exc:
        parsing.parse_document("binary.exe", b"MZ\x00\x01", enable_docling=False)
    assert exc.value.status_code == 415


def test_enterprise_qdrant_neo4j_and_llm_adapters_mocked(monkeypatch):
    # Mock qdrant_client.models so portalocker/tempfile is never touched
    fake_models = SimpleNamespace(
        Distance=SimpleNamespace(COSINE="Cosine"),
        VectorParams=lambda **kw: kw,
        PointStruct=lambda **kw: SimpleNamespace(**kw),
        FieldCondition=lambda **kw: kw,
        Filter=lambda **kw: kw,
        FilterSelector=lambda **kw: kw,
        MatchValue=lambda **kw: kw,
    )
    monkeypatch.setitem(sys.modules, "qdrant_client.models", fake_models)

    class _FakeQdrant:
        def __init__(self):
            self.upserted = []
            self.deleted = False

        def collection_exists(self, name):
            return False

        def create_collection(self, collection_name, vectors_config):
            return True

        def upsert(self, collection_name, points):
            self.upserted.extend(points)

        def query_points(self, collection_name, query, query_filter, limit, with_payload):
            pt = SimpleNamespace(
                id="c1",
                score=0.91,
                payload={
                    "chunk_id": "c1",
                    "user_id": "u1",
                    "document_id": "d1",
                    "filename": "doc.txt",
                    "ordinal": 0,
                    "text": "Qdrant payload text",
                },
            )
            return SimpleNamespace(points=[pt])

        def delete(self, collection_name, points_selector):
            self.deleted = True

    fake_q = _FakeQdrant()
    monkeypatch.setattr(enterprise, "get_qdrant_client", lambda: fake_q)
    monkeypatch.setattr(enterprise, "embed_texts", lambda texts: [[0.1, 0.2, 0.3] for _ in texts])

    assert enterprise.upsert_qdrant_chunks("u1", "d1", "doc.txt", [{"id": "c1", "text": "hello", "ordinal": 0}]) is True
    assert len(fake_q.upserted) == 1

    hits = enterprise.search_qdrant("hello", "u1", limit=5)
    assert len(hits) == 1
    assert hits[0]["text"] == "Qdrant payload text"

    enterprise.delete_qdrant_document("u1", "d1")
    assert fake_q.deleted is True

    # Mock Neo4j driver for cypher_read
    class _FakeSession:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def run(self, query, params):
            return [SimpleNamespace(data=lambda: {"manager": "Asha Patel", "region": "North"})]

    monkeypatch.setattr(enterprise, "NEO4J_URI", "bolt://localhost:7687")
    monkeypatch.setattr(enterprise, "get_neo4j_driver", lambda: SimpleNamespace(session=lambda: _FakeSession()))
    rows = enterprise.cypher_read("MATCH (m)-[:MANAGES]->(r) RETURN m.name AS manager, r.name AS region")
    assert rows and rows[0]["manager"] == "Asha Patel"

    # Mock google.genai client for generate_text_with_llm, embed_texts, caption_figure, multimodal
    class _FakeModels:
        def generate_content(self, model, contents, config=None):
            return SimpleNamespace(text="Synthesized Gemini response.")

        def embed_content(self, model, contents):
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.5, 0.6])])

    class _FakeGenAIClient:
        def __init__(self, api_key=None):
            self.models = _FakeModels()

    fake_types_mod = SimpleNamespace(
        GenerateContentConfig=lambda **kw: kw,
        Part=SimpleNamespace(from_bytes=lambda **kw: kw),
    )
    fake_genai_mod = SimpleNamespace(Client=_FakeGenAIClient, types=fake_types_mod)
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(genai=fake_genai_mod))
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai_mod)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types_mod)
    monkeypatch.setattr(enterprise, "GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setattr(parsing, "GEMINI_API_KEY", "fake-test-key")
    monkeypatch.setattr(colpali, "GEMINI_API_KEY", "fake-test-key")

    out = enterprise.generate_text_with_llm("hello", "system")
    assert out == "Synthesized Gemini response."
    ans = enterprise.answer_with_llm(
        "q",
        [{"filename": "a.txt", "text": "evidence"}],
        history=[{"role": "user", "content": "hi"}],
    )
    assert ans == "Synthesized Gemini response."
    assert parsing.caption_figure_with_gemini(b"pngbytes") == "Synthesized Gemini response."
    assert colpali.answer_multimodal_with_gemini("chart?", [{"page_image_bytes": b"png"}]) == "Synthesized Gemini response."


def test_redis_cache_local_eviction_and_delete():
    c = enterprise.RedisCache(max_local=2)
    c.client = None
    c.put("answer:u1:k1", {"v": 1})
    c.put("answer:u1:k2", {"v": 2})
    c.put("answer:u1:k3", {"v": 3})
    assert c.get("answer:u1:k1") is None
    assert c.get("answer:u1:k3") == {"v": 3}
    c.delete("answer:u1:k3")
    assert c.get("answer:u1:k3") is None
    assert c.invalidate_user("u1") == 1


def test_agent_endpoints_reindex_search_and_analytics():
    with TestClient(app) as client:
        headers = _auth_headers(client, "cov_agents@example.com")
        up = client.post(
            "/api/documents/upload",
            files={"file": ("cov.txt", b"Enterprise RAG architecture supports hybrid Qdrant search.", "text/plain")},
            headers=headers,
        )
        assert up.status_code == 200

        assert client.post("/api/documents/reindex", headers=headers).status_code == 200
        assert client.post("/api/search", json={"query": "hybrid Qdrant"}, headers=headers).status_code == 200

        for aid in ("rag", "sql", "graph", "query_analyzer", "planner", "evidence", "critic", "response"):
            r = client.post(f"/api/agents/{aid}/invoke", json={"query": "Show sales revenue and managers"}, headers=headers)
            assert r.status_code == 200
            assert "answer" in r.json()

        assert client.post("/api/agents/unknown_agent/invoke", json={"query": "hi"}, headers=headers).status_code == 404
        assert len(client.get("/api/agents", headers=headers).json()) == 9
        assert client.get("/api/agents/runs", headers=headers).status_code == 200
        assert client.get("/api/agents/metrics", headers=headers).status_code == 200
        assert client.get("/api/analytics/overview", headers=headers).status_code == 200
