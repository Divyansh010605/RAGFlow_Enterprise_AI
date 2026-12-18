from fastapi import HTTPException
from fastapi.testclient import TestClient
import pytest
from app import agents, evaluation, main as main_mod, rag
from app.database import _translate_sql, connection
from app.enterprise import cache
from app.main import app
from app.security import check_rate_limit, decode_credentials, token_for
from app.workflow import build_workflow


def _register_and_token(client: TestClient, email: str, name: str = "Tester") -> str:
    res = client.post(
        "/api/auth/register",
        json={"name": name, "email": email, "password": "password123"},
    )
    if res.status_code == 409:
        res = client.post(
            "/api/auth/login",
            json={"email": email, "password": "password123"},
        )
    return res.json()["access_token"]


def test_structure_aware_chunking_and_overlap():
    text = (
        "# Overview\n\nFirst paragraph about enterprise RAG.\n\n"
        "# Architecture\n\n" + ("Detailed architecture sentence. " * 40)
    )
    pieces = rag.chunk(text, size=300, overlap=60)
    assert len(pieces) >= 3
    assert pieces[0].startswith("# Overview")
    assert all(len(p) <= 320 for p in pieces)


def test_rrf_fusion_and_neighbor_windowing(monkeypatch):
    with TestClient(app) as client:
        tok_a = _register_and_token(client, "rag_a@example.com", "UserA")
        tok_b = _register_and_token(client, "rag_b@example.com", "UserB")

        doc_text = "\n\n".join(
            [
                "Alpha section introduces Q3 enterprise onboarding.",
                "Beta section covers quarterly security compliance.",
                "Gamma section details cloud deployment topology.",
            ]
        )
        up = client.post(
            "/api/documents/upload",
            files={"file": ("guide.txt", doc_text.encode("utf-8"), "text/plain")},
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        assert up.status_code == 200

        # Retrieve user_id for UserA and UserB
        with connection() as conn:
            uid_a = conn.execute("SELECT id FROM users WHERE email='rag_a@example.com'").fetchone()["id"]
            uid_b = conn.execute("SELECT id FROM users WHERE email='rag_b@example.com'").fetchone()["id"]

        # Verify tenant isolation: UserB cannot retrieve UserA's document
        assert rag.search("security compliance", uid_b) == []

        # Verify RRF fusion combines dense + sparse results
        sparse_only = rag._sparse_search("security compliance", uid_a, limit=5)
        assert sparse_only
        fake_dense = [dict(sparse_only[0], score=0.95)]
        monkeypatch.setattr(rag, "search_qdrant", lambda q, u, limit=10: fake_dense)
        results = rag.search("security compliance", uid_a, limit=3)
        assert results
        assert "security compliance" in results[0]["text"].lower()


def test_postgres_sql_translation():
    q = "INSERT OR IGNORE INTO conversations(id,user_id,title) VALUES(?,?,?)"
    pg = _translate_sql(q, postgres=True)
    assert pg.startswith("INSERT INTO conversations")
    assert "%s,%s,%s" in pg
    assert "ON CONFLICT DO NOTHING" in pg

    literal_q = "SELECT * FROM sales WHERE region = 'North?' AND quarter = ?"
    pg_lit = _translate_sql(literal_q, postgres=True)
    assert "'North?'" in pg_lit
    assert pg_lit.endswith("= %s")


def test_document_deduplication_and_cache_invalidation():
    with TestClient(app) as client:
        tok = _register_and_token(client, "dedup@example.com", "Dedup")
        content = b"Unique enterprise policy content for deduplication testing."

        r1 = client.post(
            "/api/documents/upload",
            files={"file": ("policy.txt", content, "text/plain")},
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert r1.status_code == 200
        assert r1.json().get("duplicate") is None
        doc_id = r1.json()["id"]

        # Duplicate upload for same user should return existing doc
        r2 = client.post(
            "/api/documents/upload",
            files={"file": ("policy_copy.txt", content, "text/plain")},
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert r2.status_code == 200
        assert r2.json().get("duplicate") is True
        assert r2.json()["id"] == doc_id

        # Populate cache via chat, then verify delete invalidates user's cache
        c1 = client.post(
            "/api/chat",
            json={"query": "What is the enterprise policy content?"},
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert c1.status_code == 200

        with connection() as conn:
            uid = conn.execute("SELECT id FROM users WHERE email='dedup@example.com'").fetchone()["id"]
        cache.put(f"answer:{uid}:cached-key", {"answer": "old", "workflow": {}})
        assert cache.get(f"answer:{uid}:cached-key") is not None

        del_res = client.delete(f"/api/documents/{doc_id}", headers={"Authorization": f"Bearer {tok}"})
        assert del_res.status_code == 200
        assert cache.get(f"answer:{uid}:cached-key") is None


def test_multi_turn_conversation_memory():
    with TestClient(app) as client:
        tok = _register_and_token(client, "memory@example.com", "MemoryUser")
        t1 = client.post(
            "/api/chat",
            json={"query": "Which region has the highest sales revenue?"},
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert t1.status_code == 200
        cid = t1.json()["conversation_id"]

        # Follow-up uses coreference ("that")
        t2 = client.post(
            "/api/chat",
            json={"query": "Who is the manager for that?", "conversation_id": cid},
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert t2.status_code == 200
        assert t2.json()["conversation_id"] == cid
        assert "sql" in t2.json()["workflow"]["sources"] or "graph" in t2.json()["workflow"]["sources"]

        hist = client.get(f"/api/chat/{cid}", headers={"Authorization": f"Bearer {tok}"})
        assert hist.status_code == 200
        assert len(hist.json()) == 4


def test_nl2sql_validation_and_offline_fallback(monkeypatch):
    with TestClient(app) as client:
        _register_and_token(client, "nl2sql@example.com", "SQLUser")

    # 1. Valid LLM-generated SQL executes safely
    monkeypatch.setattr(
        agents,
        "generate_text_with_llm",
        lambda prompt, sys, temperature=0.0: "```sql\nSELECT region, revenue FROM sales ORDER BY revenue DESC LIMIT 1\n```",
    )
    rows = agents.sql_agent(agents.AgentState(query="top region", user_id="u1"))
    assert rows and "South" in rows[0]["text"]

    # 2. Unsafe LLM-generated SQL is rejected and falls back to deterministic template
    monkeypatch.setattr(
        agents,
        "generate_text_with_llm",
        lambda prompt, sys, temperature=0.0: "SELECT * FROM users; DROP TABLE sales",
    )
    fallback_rows = agents.sql_agent(agents.AgentState(query="lowest revenue", user_id="u1"))
    assert fallback_rows and "West" in fallback_rows[0]["text"]


def test_unified_langgraph_workflow_and_chat_shape():
    with TestClient(app) as client:
        tok = _register_and_token(client, "wf@example.com", "WFUser")
        wf = build_workflow()
        out = wf.invoke(
            {"query": "What is the highest sales revenue?", "user_id": "u1", "history": []},
            config={"configurable": {"thread_id": "test-thread-1"}},
        )
        assert out["state"].answer
        assert out["state"].evaluation_score >= 0.0

        res = client.post(
            "/api/chat",
            json={"query": "What is the highest sales revenue?"},
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert res.status_code == 200
        data = res.json()
        for key in ("answer", "citations", "confidence", "workflow"):
            assert key in data


def test_ragas_retrieval_evaluation():
    with TestClient(app) as client:
        tok = _register_and_token(client, "eval@example.com", "EvalUser")
        client.post(
            "/api/documents/upload",
            files={"file": ("ragas.txt", b"RAGFlow uses hybrid Qdrant vector search and BM25 with RRF.", "text/plain")},
            headers={"Authorization": f"Bearer {tok}"},
        )
        res = client.post(
            "/api/evaluation/retrieval",
            json={"query": "How does RAGFlow perform hybrid search?"},
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert res.status_code == 200
        payload = res.json()
        assert payload["ragas_ready"] is True
        assert isinstance(payload["faithfulness"], float)
        assert 0.0 <= payload["faithfulness"] <= 1.0
        assert 0.0 <= payload["context_relevance"] <= 1.0

        # Empty context should yield 0.0 faithfulness
        empty_eval = evaluation.evaluate_retrieval("Unrelated topic xyz123", "nonexistent-user")
        assert empty_eval["faithfulness"] == 0.0


def test_jwt_logout_revocation_and_rate_limit():
    with TestClient(app) as client:
        tok = _register_and_token(client, "sec@example.com", "SecUser")
        assert client.get("/api/documents", headers={"Authorization": f"Bearer {tok}"}).status_code == 200

        logout_res = client.post("/api/auth/logout", headers={"Authorization": f"Bearer {tok}"})
        assert logout_res.status_code == 200
        assert logout_res.json()["logged_out"] is True

        # Revoked token must be rejected
        revoked_res = client.get("/api/documents", headers={"Authorization": f"Bearer {tok}"})
        assert revoked_res.status_code == 401

    # Sliding-window rate limiter check
    check_rate_limit("test_scope", "rate-user-1", limit=2, window_seconds=60)
    check_rate_limit("test_scope", "rate-user-1", limit=2, window_seconds=60)
    with pytest.raises(HTTPException) as exc:
        check_rate_limit("test_scope", "rate-user-1", limit=2, window_seconds=60)
    assert exc.value.status_code == 429


def test_prometheus_metrics_exposed():
    with TestClient(app) as client:
        tok = _register_and_token(client, "prom@example.com", "PromUser")
        client.post(
            "/api/chat",
            json={"query": "Show sales revenue"},
            headers={"Authorization": f"Bearer {tok}"},
        )
        m = client.get("/metrics")
        assert m.status_code == 200
        assert "agent_requests_total" in m.text
        assert "agent_request_latency_seconds" in m.text
        assert "ragflow_cache_hits_total" in m.text
        assert "ragflow_cache_misses_total" in m.text
        assert "ragflow_llm_fallbacks_total" in m.text
        assert "ragflow_documents_total" in m.text
