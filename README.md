# RAGFlow Enterprise AI

> **Production-grade, Multi-Agent Enterprise RAG Platform with Grounded Hybrid Retrieval, Claim Verification, and Full Offline Resilience**

RAGFlow Enterprise AI unifies hybrid document retrieval (Qdrant dense vectors + BM25 via Reciprocal Rank Fusion), safe natural-language SQL/Cypher querying, multi-turn conversation memory, claim-level grounding with abstention, and 9 specialized agents inside a single auditable FastAPI + React workspace. Every external dependency (Gemini, Qdrant, Neo4j, Redis, Docling, PaddleOCR, ColPali) is feature-flagged and degrades gracefully to deterministic offline fallbacks.

---

## Demo

> **[Demo Video / Walkthrough Placeholder]** — Add a 60-second screen recording or GIF demonstrating multi-document upload, Supervisor LangGraph execution, claim-level citations, and SQL/Graph routing.

---

## Key Features

- **9 Specialized AI Agents**:
  - **Auto Supervisor (`supervisor`)**: Typed LangGraph `StateGraph` (`docs/workflow.mmd`) with per-node timeouts, retries, checkpointing, and optional Langfuse tracing.
  - **Planner Agent (`planner`)**: Generates structured step-by-step action plans, timelines, and roadmaps from uploaded document evidence.
  - **Query Analyzer (`query_analyzer`)**: Classifies intent/complexity and selects query transformation strategy (history-aware rewrite, multi-query expansion, or HyDE) with Redis caching.
  - **Document RAG (`rag`)**: Hybrid Qdrant (`gemini-embedding-001`) + BM25/cosine search fused via RRF (`k=60`), optional `BAAI/bge-reranker-base` cross-encoder reranking, structure-aware chunking, neighbor windowing (`ordinal - 1`, `ordinal + 1`), and SHA-256 deduplication.
  - **Sales SQL (`sql`)**: Dynamic NL2SQL with strict read-only `SELECT` validation (blocking stacked statements, comments, `UNION`, and system tables) and deterministic offline template fallback.
  - **Knowledge Graph (`graph`)**: Dynamic NL2Cypher graph exploration (`cypher_read`) over Neo4j with local relational fallback.
  - **Evidence Scorer (`evidence`)**: Ranks, scores, and audits retrieved context evidence.
  - **Quality Critic (`critic`)**: Performs claim-level grounding verification (`claims`, `support_ratio`), triggers one stricter retry, and abstains below `GROUNDING_THRESHOLD`.
  - **Response Synthesizer (`response`)**: Multi-turn conversation-aware markdown synthesis via Google Gemini (`gemini-2.0-flash`, cascading to `gemini-1.5-flash` / `gemini-1.5-pro`) or deterministic offline synthesis.

- **Document Parsing, OCR & Visual Retrieval (Opt-In Flags)**:
  - `ENABLE_DOCLING`: Docling PDF/DOCX parser keeping tables whole, tracking `section_path` + `page`, and captioning figures via Gemini.
  - `ENABLE_OCR`: Scanned PDF/image detection, OpenCV preprocessing, PaddleOCR with Tesseract fallback, background worker queue, and `ocr_confidence` metadata.
  - `ENABLE_COLPALI`: Opt-in ColPali (`vidore/colpali-v1.2`) visual page retrieval merged via RRF and Gemini multimodal answering (skips gracefully without GPU).

- **Enterprise Security & Observability**:
  - JWT Bearer authentication with `jti` revocation (`POST /api/auth/logout`), RBAC (`admin`, `manager`, `employee`, `viewer`), and sliding-window rate limiting on `/api/chat` and `/api/documents/upload`.
  - Startup refusal on weak/placeholder `JWT_SECRET` in non-test environments, Pydantic `SecretStr` masking, log secret redaction, and `scripts/generate_env.py`.
  - Pre-ingestion prompt-injection guard, relational `audit_logs`, Prometheus `/metrics`, and Grafana dashboard.

---

## Architecture Overview

```mermaid
graph TD
    User(["User / Browser UI"]) -->|HTTP / REST| API["FastAPI Backend Server"]

    subgraph SG1["LangGraph Supervisor Pipeline"]
        Start(["START"]) --> QA["query_analyzer + Query Transform"]
        QA --> Plan["planner"]
        Plan --> Retrieve["Parallel Retrieve (Qdrant + BM25 + ColPali + NL2SQL + NL2Cypher)"]
        Retrieve --> Evidence["evidence + Reranker"]
        Evidence -->|low coverage| Retry["retry_retrieve"]
        Retry --> Evidence
        Evidence -->|sufficient| Critic["critic (Claim Grounding)"]
        Critic --> Response["response (Gemini / Offline Synth)"]
        Response --> End(["END"])
    end

    API --> Start

    subgraph SG2["Data & Storage Layer"]
        Retrieve -->|Dense + Visual RRF| Qdrant[("Qdrant")]
        Retrieve -->|Read-Only SQL| SQLDB[("SQLite / PostgreSQL 16")]
        Retrieve -->|Read-Only Cypher| Neo4j[("Neo4j 5")]
        QA -->|Cache Transforms & Answers| Redis[("Redis 7 / In-Memory")]
    end
```

---

## Evaluation & Ablation Results

Run the evaluation suite against `eval/gold.jsonl` (10 starter questions) and auto-update this table via:

```bash
python scripts/run_eval.py --update-readme
```

<!-- EVAL_TABLE_START -->
| Config | Queries | Recall@5 | MRR | nDCG@5 | Faithfulness |
|---|---:|---:|---:|---:|---:|
| `sparse_only` | 10 | 1.0000 | 0.8000 | 0.8524 | 1.0000 |
| `hybrid_rrf` | 10 | 1.0000 | 0.8000 | 0.8524 | 1.0000 |
<!-- EVAL_TABLE_END -->

---

## Latency & Cost Profile

| Mode | Typical Latency | External API Cost | Notes |
|---|---:|---:|---|
| Cache hit (`RedisCache`) | < 5 ms | $0 | Invalidated automatically on upload/delete/reindex |
| Offline deterministic mode | 15–80 ms | $0 | Local BM25 + cosine, SQLite, deterministic synthesis |
| Production LLM (`gemini-2.0-flash`) | 600–1,800 ms | Low (~0.1–0.5c/query) | Scales with `ENABLE_RERANKER` / `ENABLE_QUERY_TRANSFORM` |

---

## Known Limitations

- **Evaluation corpus scale**: `eval/gold.jsonl` ships with 10 starter questions over a 4-document synthetic corpus; expand it with domain-specific PDFs/tables for production benchmarking.
- **Heavy ML extras**: `docling`, `paddleocr`, `sentence-transformers`, and `colpali_engine` are optional runtime dependencies and are not required for core CI or offline mode.
- **ColPali GPU requirement**: Visual page indexing/retrieval (`ENABLE_COLPALI=true`) skips automatically when CUDA GPUs are unavailable.

---

## Quick Start (Cross-Platform)

### 1. Clone & Generate Environment Secrets

`scripts/generate_env.py` reads `.env.example` and creates `.env` with fresh random secrets (`JWT_SECRET`, `POSTGRES_PASSWORD`, `NEO4J_PASSWORD`):

**macOS / Linux:**
```bash
git clone https://github.com/Divyansh010605/RAGFlow_Enterprise_AI.git
cd RAGFlow_Enterprise_AI
python3 scripts/generate_env.py
```

**Windows (PowerShell):**
```powershell
git clone https://github.com/Divyansh010605/RAGFlow_Enterprise_AI.git
cd RAGFlow_Enterprise_AI
python scripts/generate_env.py
```

*(Pass `--force` if you want to overwrite an existing `.env`. Optionally add `GEMINI_API_KEY` to `.env` for live Gemini synthesis; leave it blank for deterministic offline mode.)*

### 2. Run with Docker Compose (Recommended)

```bash
docker compose up --build
```

- **Frontend Workspace**: `http://localhost:5173`
- **Backend Swagger API Docs**: `http://localhost:8000/docs`
- **Prometheus Metrics**: `http://localhost:9090`
- **Grafana Dashboard**: `http://localhost:3000`

### 3. Local Development (Without Docker)

**Backend (macOS / Linux):**
```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

**Backend (Windows PowerShell):**
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

**Frontend (All Platforms):**
```bash
cd frontend
npm install
npm run dev
```

---

## Key Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `APP_ENV` | `development` | `development`, `production`, or `test` |
| `JWT_SECRET` | *(required)* | >=32-char signing secret (refuses weak values on startup) |
| `DATABASE_URL` | `sqlite:///./ragflow.db` | SQLite path or `postgresql://...` |
| `GEMINI_API_KEY` | *(empty = offline)* | Google Gemini API key |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Primary Gemini model (fallback: `gemini-1.5-flash`, `gemini-1.5-pro`) |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-001` | Dense embedding model for Qdrant |
| `ENABLE_RERANKER` | `false` | Enable `BAAI/bge-reranker-base` cross-encoder reranking |
| `ENABLE_QUERY_TRANSFORM` | `true` | Enable rewrite / multi-query / HyDE |
| `ENABLE_CLAIM_GROUNDING` | `true` | Enable claim-level verification and abstention |
| `ENABLE_LANGFUSE` | `false` | Enable Langfuse workflow tracing |
| `ENABLE_DOCLING` | `false` | Enable Docling PDF/DOCX structural parsing |
| `ENABLE_OCR` | `false` | Enable OpenCV + PaddleOCR/Tesseract pipeline |
| `ENABLE_COLPALI` | `false` | Enable opt-in ColPali visual retrieval (requires GPU) |

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/auth/register` | Register new user account |
| `POST` | `/api/auth/login` | Authenticate user & return JWT token |
| `POST` | `/api/auth/logout` | Revoke active JWT token (`jti`) |
| `GET` | `/api/documents` | List indexed documents for active user |
| `POST` | `/api/documents/upload` | Upload, deduplicate (SHA-256) & index file (or queue OCR) |
| `POST` | `/api/documents/reindex` | Reindex user documents into Qdrant & invalidate cache |
| `DELETE` | `/api/documents/{id}` | Remove document, chunks, vectors & invalidate cache |
| `POST` | `/api/chat` | Execute unified LangGraph or targeted agent with multi-turn memory |
| `GET` | `/api/agents` | List active agent statistics & run counts |
| `POST` | `/api/agents/{id}/invoke` | Directly invoke a specific agent |
| `POST` | `/api/sql/query` | Execute safe, read-only SQL queries |
| `POST` | `/api/evaluation/retrieval` | Compute RAGAS-style `context_relevance` and `faithfulness` |
| `GET` | `/api/analytics/overview` | Fetch workspace performance analytics |
| `GET` | `/metrics` | Expose Prometheus metrics (`text/plain`) |
