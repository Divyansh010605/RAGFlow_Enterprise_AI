import os
from pathlib import Path

def _load_env():
    for base in [Path.cwd(), Path(__file__).resolve().parent.parent.parent]:
        env_path = base / ".env"
        if env_path.is_file():
            try:
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k, v = k.strip(), v.strip().strip('"').strip("'")
                        if k not in os.environ:
                            os.environ[k] = v
                break
            except Exception:
                pass

_load_env()

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./ragflow.db")
JWT_SECRET = os.getenv("JWT_SECRET", "development-secret-change-me")
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", "10485760"))
REDIS_URL = os.getenv("REDIS_URL", "")
QDRANT_URL = os.getenv("QDRANT_URL", "")
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
_raw_gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_API_KEY = "" if _raw_gemini_key in {"", "your_gemini_api_key_here", "changeme"} else _raw_gemini_key
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "ragflow_chunks")
RATE_LIMIT_CHAT = int(os.getenv("RATE_LIMIT_CHAT", "60"))
RATE_LIMIT_UPLOAD = int(os.getenv("RATE_LIMIT_UPLOAD", "30"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))

# Phase 1: Cross-encoder reranker
ENABLE_RERANKER = os.getenv("ENABLE_RERANKER", "false").lower() == "true"
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
RERANKER_TOP_N = int(os.getenv("RERANKER_TOP_N", "50"))
RERANKER_KEEP_K = int(os.getenv("RERANKER_KEEP_K", "6"))

# Phase 2: Query transformation
ENABLE_QUERY_TRANSFORM = os.getenv("ENABLE_QUERY_TRANSFORM", "true").lower() == "true"
QUERY_TRANSFORM_DEFAULT = os.getenv("QUERY_TRANSFORM_DEFAULT", "auto")

# Phase 3: Claim-level grounding
ENABLE_CLAIM_GROUNDING = os.getenv("ENABLE_CLAIM_GROUNDING", "true").lower() == "true"
GROUNDING_THRESHOLD = float(os.getenv("GROUNDING_THRESHOLD", "0.4"))

# Phase 4: LangGraph & Langfuse tracing
ENABLE_LANGFUSE = os.getenv("ENABLE_LANGFUSE", "false").lower() == "true"
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")
WORKFLOW_NODE_TIMEOUT_SECONDS = float(os.getenv("WORKFLOW_NODE_TIMEOUT_SECONDS", "15.0"))
WORKFLOW_MAX_RETRIES = int(os.getenv("WORKFLOW_MAX_RETRIES", "1"))

# Phase 5: Docling parsing
ENABLE_DOCLING = os.getenv("ENABLE_DOCLING", "false").lower() == "true"

# Phase 6: OCR pipeline
ENABLE_OCR = os.getenv("ENABLE_OCR", "false").lower() == "true"
OCR_ENGINE = os.getenv("OCR_ENGINE", "paddleocr")

# Phase 7: ColPali visual retrieval
ENABLE_COLPALI = os.getenv("ENABLE_COLPALI", "false").lower() == "true"
COLPALI_MODEL = os.getenv("COLPALI_MODEL", "vidore/colpali-v1.2")

