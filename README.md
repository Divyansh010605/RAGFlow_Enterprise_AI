# RAGFlow Enterprise AI

> **Production-grade, Agentic RAG Platform with Grounded Multi-Source Intelligence**

RAGFlow Enterprise AI is an enterprise-oriented Agentic RAG platform. It combines vector retrieval, SQL database querying, knowledge graph exploration, and 9 specialized AI agents inside a unified, high-performance interface.

---

## Key Features

- **9 Specialized AI Agents**:
  - **Auto Supervisor (`supervisor`)**: Multi-source orchestration pipeline.
  - **Planner Agent (`planner`)**: Generates structured step-by-step action plans, timelines, and roadmaps from uploaded document evidence.
  - **Query Analyzer (`query_analyzer`)**: Classifies query intent, complexity, and target data sources.
  - **Document RAG (`rag`)**: Hybrid Qdrant dense vector (`gemini-embedding-001`) + BM25/cosine search fused via Reciprocal Rank Fusion (RRF), structure-aware chunking, neighboring-chunk windowing, and SHA-256 deduplication (`.pdf`, `.docx`, `.txt`, `.csv`, `.xlsx`, `.md`).
  - **Sales SQL (`sql`)**: Dynamic NL2SQL with strict read-only validation (`validate_sales_sql`) and deterministic offline template fallback.
  - **Knowledge Graph (`graph`)**: Dynamic NL2Cypher graph exploration (`cypher_read`) with local relational fallback.
  - **Evidence Scorer (`evidence`)**: Ranks, scores, and audits retrieved context evidence.
  - **Quality Critic (`critic`)**: Evaluates retrieval precision, context relevance, and RAGAS-style faithfulness.
  - **Response Synthesizer (`response`)**: Multi-turn conversation-aware markdown synthesis via Google Gemini or deterministic offline fallback.

- **Integrated Chat Agent Selector**:
  - Switch between all 9 agents right from the composer toolbar attached directly above the prompt box.
  - Instant confidence scores, citation chips, and execution latency for every message.

- **Enterprise Security & Auditability**:
  - JWT Bearer Authentication with `jti` token revocation (`POST /api/auth/logout`) & Role-Based Access Control (Admin, Manager, Employee, Viewer).
  - Sliding-window rate limiting (Redis-backed with in-memory fallback) on `/api/chat` and `/api/documents/upload`.
  - Real-time prompt-injection guard screening incoming documents.
  - Comprehensive audit logging and Prometheus metrics (`/metrics`) for all chat, search, document, cache, and SQL operations.

- **Dual Mode Engine (Offline Fallback + Production LLM)**:
  - **LLM Engine**: Powered by Google Gemini (`gemini-2.5-flash` / `gemini-3.6-flash`).
  - **Deterministic Offline Engine**: Smart sentence-level keyword extraction and structured evidence synthesis when offline.

---

## Architecture Overview

```mermaid
graph TD
    User([User / Browser UI]) -->|HTTP / REST| API[FastAPI Backend Server]
    
    subgraph Multi-Agent Dispatch
        API --> Supervisor[Auto Supervisor]
        API --> Planner[Planner Agent]
        API --> Analyzer[Query Analyzer]
        API --> RAG[Document RAG]
        API --> SQLAgent[Sales SQL]
        API --> GraphAgent[Knowledge Graph]
        API --> Evidence[Evidence Scorer]
        API --> Critic[Quality Critic]
        API --> Response[Response Synthesizer]
    end

    subgraph Data & Storage Layer
        RAG -->|Hybrid Vector Search| VectorDB[(Qdrant / In-Process Index)]
        SQLAgent -->|Read-Only SQL| SQLDB[(SQLite / PostgreSQL)]
        GraphAgent -->|Cypher Queries| Neo4j[(Neo4j Graph Database)]
        Supervisor -->|Cache Answers| Redis[(Redis Cache)]
    end

    subgraph LLM & Synthesis
        Supervisor --> Gemini[Google Gemini LLM]
        Response --> Gemini
        Planner --> Gemini
    end
```

---

## Quick Start

### 1. Run with Docker Compose (Recommended)

```bash
# 1. Clone the repository
git clone https://github.com/Divyansh010605/RAGFlow_Enterprise_AI.git
cd RAGFlow_Enterprise_AI

# 2. Configure environment variables
copy .env.example .env

# 3. Launch all services
docker compose up --build
```

- **Frontend Workspace**: `http://localhost:5173`
- **Backend Swagger API Docs**: `http://localhost:8000/docs`
- **Prometheus Metrics**: `http://localhost:9090`
- **Grafana Dashboard**: `http://localhost:3000`

---

### 2. Manual Backend Setup (Local Development)

```bash
cd backend

# Create virtual environment
python -m venv .venv

# Activate virtual environment (Windows)
.venv\Scripts\activate
# (Linux/macOS: source .venv/bin/activate)

# Install dependencies
pip install -r requirements.txt

# Run backend dev server
uvicorn app.main:app --reload --port 8000
```

---

### 3. Manual Frontend Setup (Local Development)

```bash
cd frontend

# Install dependencies
npm install

# Run dev server
npm run dev
```

---

## Environment Variables

Create a `.env` file in the root directory (based on `.env.example`):

```ini
JWT_SECRET=change-me-before-deployment
DATABASE_URL=sqlite:///./ragflow.db
CORS_ORIGINS=http://localhost:5173,http://localhost
MAX_UPLOAD_BYTES=10485760

# Database & Cache URLs
POSTGRES_PASSWORD=ragflow_dev_password
REDIS_URL=redis://redis:6379/0
QDRANT_URL=http://qdrant:6333
NEO4J_URI=bolt://neo4j:7687
NEO4J_PASSWORD=ragflow_dev_password

# Gemini LLM Credentials
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.0-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
QDRANT_COLLECTION=ragflow_chunks

# Rate Limiting
RATE_LIMIT_CHAT=60
RATE_LIMIT_UPLOAD=30
RATE_LIMIT_WINDOW_SECONDS=60
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/auth/register` | Register new user account |
| `POST` | `/api/auth/login` | Authenticate user & return JWT token |
| `POST` | `/api/auth/logout` | Revoke active JWT token (`jti`) |
| `GET` | `/api/documents` | List indexed documents for active user |
| `POST` | `/api/documents/upload` | Upload, deduplicate (SHA-256) & index file |
| `POST` | `/api/documents/reindex` | Reindex user documents into Qdrant & invalidate cache |
| `DELETE` | `/api/documents/{id}` | Remove document, chunks, vectors & invalidate cache |
| `POST` | `/api/chat` | Execute unified LangGraph or targeted agent with multi-turn memory |
| `GET` | `/api/agents` | List active agent statistics & run counts |
| `POST` | `/api/agents/{id}/invoke` | Directly invoke a specific agent |
| `POST` | `/api/sql/query` | Execute safe, read-only SQL queries |
| `POST` | `/api/evaluation/retrieval` | Compute RAGAS-style `context_relevance` and `faithfulness` |
| `GET` | `/api/analytics/overview` | Fetch workspace performance analytics |
| `GET` | `/metrics` | Expose Prometheus metrics (`text/plain`) |

---
