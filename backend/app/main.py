from contextlib import asynccontextmanager
from hashlib import sha256
from io import BytesIO
import os
from pathlib import Path
import re
from time import perf_counter
from uuid import uuid4
from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import PlainTextResponse
from .agents import (
    invoke_critic_agent,
    invoke_evidence_agent,
    invoke_graph_agent,
    invoke_planner_agent,
    invoke_query_analyzer_agent,
    invoke_rag_agent,
    invoke_sql_agent,
    run,
)
from .colpali import index_pdf_pages_colpali
from .config import (
    CORS_ORIGINS,
    MAX_UPLOAD_BYTES,
    RATE_LIMIT_CHAT,
    RATE_LIMIT_UPLOAD,
    RATE_LIMIT_WINDOW_SECONDS,
)
from .database import connection, initialize
from .enterprise import cache, delete_qdrant_document, upsert_qdrant_chunks
from .evaluation import evaluate_retrieval
from .models import ChatRequest, LoginRequest, RegisterRequest, SQLRequest
from .observability import (
    AGENT_REQUEST_LATENCY_SECONDS,
    AGENT_REQUESTS_TOTAL,
    render_metrics,
)
from .ocr import IMAGE_EXTENSIONS, extract_with_ocr, is_scanned_document
from .parsing import parse_document
from .rag import chunk, chunk_blocks, search
from .security import (
    audit,
    current_user,
    hash_password,
    rate_limit,
    revoke_token,
    token_for,
    validate_sales_sql,
    verify_password,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    initialize()
    yield


app = FastAPI(title="RAGFlow Enterprise AI", version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "services": {"database": "ready", "retrieval": "hybrid-rrf", "graph": "local-adapter"},
    }


@app.get("/metrics", response_class=PlainTextResponse)
def metrics():
    with connection() as conn:
        docs = conn.execute("SELECT count(*) c FROM documents").fetchone()["c"]
    body, content_type = render_metrics(docs)
    return PlainTextResponse(content=body, media_type=content_type)


@app.post("/api/auth/register")
def register(body: RegisterRequest):
    user_id = str(uuid4())
    with connection() as conn:
        is_first = not bool(conn.execute("SELECT 1 FROM users LIMIT 1").fetchone())
        assigned_role = "admin" if is_first else "employee"
        user = {"id": user_id, "name": body.name, "email": str(body.email).lower(), "role": assigned_role}
        try:
            conn.execute(
                "INSERT INTO users(id,name,email,password_hash,role) VALUES(?,?,?,?,?)",
                (user["id"], user["name"], user["email"], hash_password(body.password), user["role"]),
            )
        except Exception as exc:
            err = str(exc).lower()
            if "unique" in err or "duplicate" in err:
                raise HTTPException(409, "Email already registered")
            raise
    audit(user["id"], "register", "user")
    return {"access_token": token_for(user), "token_type": "bearer", "user": user}


@app.post("/api/auth/login")
def login(body: LoginRequest):
    with connection() as conn:
        row = conn.execute("SELECT * FROM users WHERE email=?", (str(body.email).lower(),)).fetchone()
    if not row or not verify_password(body.password, row["password_hash"]):
        raise HTTPException(401, "Invalid email or password")
    user = {k: row[k] for k in ("id", "name", "email", "role")}
    audit(user["id"], "login", "session")
    return {"access_token": token_for(user), "token_type": "bearer", "user": user}


@app.post("/api/auth/logout")
def logout(user=Depends(current_user)):
    revoke_token(user.get("_jti"), user.get("_exp"))
    audit(user["id"], "logout", "session")
    return {"logged_out": True}


def extract(filename: str, raw: bytes) -> str:
    blocks = parse_document(filename, raw)
    return "\n\n".join(b["text"] for b in blocks if b.get("text"))


def _process_ocr_background(document_id: str, user_id: str, filename: str, raw: bytes) -> None:
    import json as _json

    blocks = extract_with_ocr(filename, raw, enabled=True)
    if not blocks:
        with connection() as conn:
            conn.execute("UPDATE documents SET status='failed' WHERE id=? AND user_id=?", (document_id, user_id))
        return
    pieces = chunk_blocks(blocks)
    chunk_records = [
        {"id": str(uuid4()), "text": p["text"], "ordinal": i, "metadata": p["metadata"]}
        for i, p in enumerate(pieces)
    ]
    preview = " ".join(b["text"] for b in blocks)[:200]
    with connection() as conn:
        conn.execute(
            "UPDATE documents SET content=?, status='ready' WHERE id=? AND user_id=?",
            (preview, document_id, user_id),
        )
        conn.executemany(
            "INSERT INTO chunks(id,document_id,text,ordinal,metadata) VALUES(?,?,?,?,?)",
            [(c["id"], document_id, c["text"], c["ordinal"], _json.dumps(c["metadata"])) for c in chunk_records],
        )
    upsert_qdrant_chunks(user_id, document_id, filename, chunk_records)
    cache.invalidate_user(user_id)


@app.post("/api/documents/upload")
async def upload(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user=Depends(rate_limit("upload", RATE_LIMIT_UPLOAD, RATE_LIMIT_WINDOW_SECONDS)),
):
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File exceeds upload limit")
    fname = file.filename or "upload.txt"
    suffix = Path(fname).suffix.lower()

    if suffix in IMAGE_EXTENSIONS:
        from .config import ENABLE_OCR

        if not (ENABLE_OCR or os.getenv("ENABLE_OCR", "").lower() == "true"):
            raise HTTPException(415, "Supported formats: PDF, DOCX, TXT, CSV, XLSX, Markdown")
        did = str(uuid4())
        with connection() as conn:
            conn.execute(
                "INSERT INTO documents(id,user_id,filename,file_type,content,status,content_hash) VALUES(?,?,?,?,?,?,?)",
                (did, user["id"], fname, suffix, "OCR processing...", "processing", sha256(raw).hexdigest()),
            )
        background_tasks.add_task(_process_ocr_background, did, user["id"], fname, raw)
        audit(user["id"], "upload_ocr_queued", did)
        return {"id": did, "filename": fname, "status": "processing", "chunks": 0}

    blocks = parse_document(fname, raw)
    if is_scanned_document(fname, blocks):
        ocr_blocks = extract_with_ocr(fname, raw)
        if ocr_blocks:
            blocks = ocr_blocks
    text = "\n\n".join(b["text"] for b in blocks if b.get("text"))
    if len(text.strip()) < 3:
        raise HTTPException(422, "No extractable text found")
    if re.search(
        r"(?i)\bignore\s+(all\s+|previous\s+)?instructions\b|\breveal\s+(the\s+)?(system\s+prompt|confidential\b)|\bdeveloper\s+mode\s+output\b",
        text,
    ):
        audit(user["id"], "blocked_prompt_injection", file.filename or "upload")
        raise HTTPException(422, "Document blocked by prompt-injection guard")

    content_hash = sha256(text.strip().encode("utf-8")).hexdigest()
    with connection() as conn:
        existing = conn.execute(
            "SELECT id, filename, status FROM documents WHERE user_id=? AND content_hash=? AND status='ready'",
            (user["id"], content_hash),
        ).fetchone()
        if existing:
            chunk_count = conn.execute(
                "SELECT count(*) c FROM chunks WHERE document_id=?", (existing["id"],)
            ).fetchone()["c"]
            return {
                "id": existing["id"],
                "filename": existing["filename"],
                "status": existing["status"],
                "chunks": chunk_count,
                "duplicate": True,
            }

    import json as _json

    did = str(uuid4())
    pieces = chunk_blocks(blocks)
    chunk_records = [
        {"id": str(uuid4()), "text": p["text"], "ordinal": i, "metadata": p["metadata"]}
        for i, p in enumerate(pieces)
    ]
    content_preview = text.strip()[:200]
    with connection() as conn:
        conn.execute(
            "INSERT INTO documents(id,user_id,filename,file_type,content,status,content_hash) VALUES(?,?,?,?,?,?,?)",
            (did, user["id"], file.filename, Path(file.filename or "").suffix, content_preview, "ready", content_hash),
        )
        conn.executemany(
            "INSERT INTO chunks(id,document_id,text,ordinal,metadata) VALUES(?,?,?,?,?)",
            [(c["id"], did, c["text"], c["ordinal"], _json.dumps(c["metadata"])) for c in chunk_records],
        )

    upsert_qdrant_chunks(user["id"], did, file.filename or "upload.txt", chunk_records)
    if suffix == ".pdf":
        index_pdf_pages_colpali(user["id"], did, fname, raw)
    cache.invalidate_user(user["id"])
    audit(user["id"], "upload", did)
    return {"id": did, "filename": file.filename, "status": "ready", "chunks": len(pieces)}


@app.get("/api/documents")
def documents(user=Depends(current_user)):
    with connection() as conn:
        rows = conn.execute(
            "SELECT id,filename,file_type,status,created_at FROM documents WHERE user_id=? ORDER BY created_at DESC",
            (user["id"],),
        ).fetchall()
    return [dict(x) for x in rows]


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str, user=Depends(current_user)):
    with connection() as conn:
        if not conn.execute("SELECT 1 FROM documents WHERE id=? AND user_id=?", (document_id, user["id"])).fetchone():
            raise HTTPException(404, "Document not found")
        conn.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
        conn.execute("DELETE FROM documents WHERE id=?", (document_id,))
    delete_qdrant_document(user["id"], document_id)
    cache.invalidate_user(user["id"])
    audit(user["id"], "delete_document", document_id)
    return {"deleted": True}


@app.post("/api/search")
def retrieve(body: ChatRequest, user=Depends(current_user)):
    return {"results": search(body.query, user["id"])}


@app.post("/api/documents/reindex")
def reindex(user=Depends(current_user)):
    with connection() as conn:
        docs = conn.execute(
            "SELECT id, filename FROM documents WHERE user_id=? AND status='ready'",
            (user["id"],),
        ).fetchall()
        total_chunks = 0
        for doc in docs:
            rows = conn.execute(
                "SELECT id, text, ordinal FROM chunks WHERE document_id=? ORDER BY ordinal",
                (doc["id"],),
            ).fetchall()
            chunk_records = [{"id": r["id"], "text": r["text"], "ordinal": r["ordinal"]} for r in rows]
            total_chunks += len(chunk_records)
            if chunk_records:
                upsert_qdrant_chunks(user["id"], doc["id"], doc["filename"], chunk_records)
    cache.invalidate_user(user["id"])
    audit(user["id"], "reindex", "documents")
    return {"status": "completed", "indexed_chunks": total_chunks}


@app.post("/api/sql/query")
def safe_sql(body: SQLRequest, user=Depends(current_user)):
    query = validate_sales_sql(body.query)
    try:
        with connection() as conn:
            rows = [dict(row) for row in conn.execute(query).fetchall()]
    except Exception as exc:
        raise HTTPException(422, f"SQL execution rejected: {exc}")
    audit(user["id"], "sql_query", "sales")
    return {"rows": rows, "count": len(rows), "read_only": True}


def _load_conversation_history(conversation_id: str | None, user_id: str) -> list[dict]:
    if not conversation_id:
        return []
    with connection() as conn:
        existing = conn.execute("SELECT user_id FROM conversations WHERE id=?", (conversation_id,)).fetchone()
        if existing and existing["user_id"] != user_id:
            raise HTTPException(403, "Access denied to conversation")
        if not existing:
            return []
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE conversation_id=? ORDER BY created_at DESC LIMIT 10",
            (conversation_id,),
        ).fetchall()
    return [dict(r) for r in reversed(rows)]


@app.post("/api/chat")
def chat(
    body: ChatRequest,
    user=Depends(rate_limit("chat", RATE_LIMIT_CHAT, RATE_LIMIT_WINDOW_SECONDS)),
):
    agent_id = body.agent_id or "supervisor"
    cid = body.conversation_id or str(uuid4())
    history = _load_conversation_history(body.conversation_id, user["id"])

    started = perf_counter()
    if agent_id and agent_id != "supervisor":
        dispatch = {
            "rag": lambda: invoke_rag_agent(body.query, user["id"], history=history),
            "sql": lambda: invoke_sql_agent(body.query, user["id"], history=history),
            "graph": lambda: invoke_graph_agent(body.query, user["id"], history=history),
            "response": lambda: run(body.query, user["id"], history=history, conversation_id=cid),
            "query_analyzer": lambda: invoke_query_analyzer_agent(body.query, user["id"], history=history),
            "planner": lambda: invoke_planner_agent(body.query, user["id"], history=history),
            "evidence": lambda: invoke_evidence_agent(body.query, user["id"], history=history),
            "critic": lambda: invoke_critic_agent(body.query, user["id"], history=history),
        }
        fn = dispatch.get(
            agent_id,
            lambda: run(body.query, user["id"], history=history, conversation_id=cid),
        )
        res = fn()
        if "answer" not in res:
            res = {
                "answer": str(res),
                "citations": [],
                "confidence": res.get("context_relevance", 0),
                "workflow": {"latency_ms": 1},
            }
        result = {
            "answer": res["answer"],
            "citations": res.get("citations", []),
            "confidence": res.get("confidence", 1.0),
            "workflow": res.get(
                "workflow",
                {
                    "intent": "single_agent",
                    "complexity": "simple",
                    "sources": [agent_id],
                    "plan": [f"Execute {agent_id} agent"],
                    "latency_ms": res.get("latency_ms", 1),
                },
            ),
        }
    else:
        result = run(body.query, user["id"], history=history, conversation_id=cid)

    elapsed_s = perf_counter() - started
    AGENT_REQUESTS_TOTAL.labels(agent_id=agent_id).inc()
    AGENT_REQUEST_LATENCY_SECONDS.labels(agent_id=agent_id).observe(elapsed_s)

    with connection() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO conversations(id,user_id,title) VALUES(?,?,?)",
            (cid, user["id"], body.query[:80]),
        )
        conn.executemany(
            "INSERT INTO messages(id,conversation_id,role,content) VALUES(?,?,?,?)",
            [
                (str(uuid4()), cid, "user", body.query),
                (str(uuid4()), cid, "assistant", result["answer"]),
            ],
        )
        conn.execute(
            "INSERT INTO agent_runs(id,user_id,query,status,latency_ms,agent_id) VALUES(?,?,?,?,?,?)",
            (str(uuid4()), user["id"], body.query, "completed", result.get("workflow", {}).get("latency_ms", 1), agent_id),
        )
    audit(user["id"], f"chat:{agent_id}", cid)
    return {"conversation_id": cid, "agent_id": agent_id, **result}


@app.get("/api/chat/{conversation_id}")
def history(conversation_id: str, user=Depends(current_user)):
    with connection() as conn:
        allowed = conn.execute(
            "SELECT 1 FROM conversations WHERE id=? AND user_id=?",
            (conversation_id, user["id"]),
        ).fetchone()
        if not allowed:
            raise HTTPException(404, "Conversation not found")
        rows = conn.execute(
            "SELECT role,content,created_at FROM messages WHERE conversation_id=? ORDER BY created_at",
            (conversation_id,),
        ).fetchall()
    return [dict(x) for x in rows]


AGENT_DESCRIPTIONS = {
    "supervisor": "Orchestrates all other agents to produce a grounded answer",
    "query_analyzer": "Classifies intent, complexity, and required data sources",
    "planner": "Builds the step-by-step retrieval plan",
    "rag": "Retrieves relevant chunks from your uploaded documents",
    "sql": "Queries the structured sales database",
    "graph": "Explores organisational relationships and hierarchies",
    "evidence": "Scores and ranks retrieved evidence by relevance",
    "critic": "Evaluates answer quality and flags uncertainty",
    "response": "Synthesises all evidence into a final cited answer",
}


@app.get("/api/agents")
def agents(user=Depends(current_user)):
    agent_ids = list(AGENT_DESCRIPTIONS.keys())
    with connection() as conn:
        stats = {
            row["agent_id"]: dict(row)
            for row in conn.execute(
                "SELECT agent_id, count(*) run_count, max(created_at) last_run FROM agent_runs WHERE user_id=? AND agent_id IS NOT NULL GROUP BY agent_id",
                (user["id"],),
            ).fetchall()
        }
    return [
        {
            "id": aid,
            "status": "ready",
            "description": AGENT_DESCRIPTIONS[aid],
            "run_count": stats.get(aid, {}).get("run_count", 0),
            "last_run": stats.get(aid, {}).get("last_run"),
        }
        for aid in agent_ids
    ]


@app.get("/api/agents/runs")
def agent_runs(user=Depends(current_user)):
    with connection() as conn:
        rows = conn.execute(
            "SELECT id,query,status,latency_ms,agent_id,created_at FROM agent_runs WHERE user_id=? ORDER BY created_at DESC LIMIT 50",
            (user["id"],),
        ).fetchall()
    return [dict(row) for row in rows]


@app.get("/api/agents/metrics")
def agent_metrics(user=Depends(current_user)):
    with connection() as conn:
        row = conn.execute(
            "SELECT count(*) total,coalesce(avg(latency_ms),0) average_latency FROM agent_runs WHERE user_id=?",
            (user["id"],),
        ).fetchone()
    return {
        "total_runs": row["total"],
        "success_rate": 100 if row["total"] else 0,
        "average_latency_ms": round(row["average_latency"]),
    }


@app.post("/api/agents/{agent_id}/invoke")
def invoke_agent(agent_id: str, body: ChatRequest, user=Depends(current_user)):
    started = perf_counter()
    dispatch = {
        "rag": lambda: invoke_rag_agent(body.query, user["id"]),
        "sql": lambda: invoke_sql_agent(body.query, user["id"]),
        "graph": lambda: invoke_graph_agent(body.query, user["id"]),
        "supervisor": lambda: run(body.query, user["id"]),
        "response": lambda: run(body.query, user["id"]),
        "query_analyzer": lambda: invoke_query_analyzer_agent(body.query, user["id"]),
        "planner": lambda: invoke_planner_agent(body.query, user["id"]),
        "evidence": lambda: invoke_evidence_agent(body.query, user["id"]),
        "critic": lambda: invoke_critic_agent(body.query, user["id"]),
    }
    if agent_id not in dispatch:
        raise HTTPException(404, f"Agent '{agent_id}' not found. Available: {', '.join(dispatch)}")
    result = dispatch[agent_id]()
    elapsed_s = perf_counter() - started
    latency = round(elapsed_s * 1000)

    AGENT_REQUESTS_TOTAL.labels(agent_id=agent_id).inc()
    AGENT_REQUEST_LATENCY_SECONDS.labels(agent_id=agent_id).observe(elapsed_s)

    with connection() as conn:
        conn.execute(
            "INSERT INTO agent_runs(id,user_id,query,status,latency_ms,agent_id) VALUES(?,?,?,?,?,?)",
            (str(uuid4()), user["id"], body.query, "completed", latency, agent_id),
        )
    audit(user["id"], f"invoke_agent:{agent_id}", "agents")
    if "answer" not in result:
        result = {
            "answer": str(result),
            "citations": [],
            "confidence": result.get("context_relevance", 0),
            "latency_ms": latency,
        }
    return {"agent_id": agent_id, **result}


@app.get("/api/analytics/overview")
def analytics(user=Depends(current_user)):
    with connection() as conn:
        docs = conn.execute("SELECT count(*) c FROM documents WHERE user_id=?", (user["id"],)).fetchone()["c"]
        row = conn.execute(
            "SELECT count(*) runs, coalesce(avg(latency_ms),0) latency FROM agent_runs WHERE user_id=?",
            (user["id"],),
        ).fetchone()
    return {
        "documents": docs,
        "queries": row["runs"],
        "active_agents": 9,
        "average_latency_ms": round(row["latency"]),
        "success_rate": 100 if row["runs"] else 0,
    }


@app.post("/api/evaluation/retrieval")
def evaluate(body: ChatRequest, user=Depends(current_user)):
    result = evaluate_retrieval(body.query, user["id"])
    audit(user["id"], "evaluate_retrieval", "rag")
    return result
