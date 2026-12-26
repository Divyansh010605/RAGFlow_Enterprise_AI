import logging
import os
from pathlib import Path
import re
import secrets
from pydantic import BaseModel, SecretStr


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

WEAK_SECRETS = {
    "",
    "development-secret-change-me",
    "change-me-before-deployment",
    "changeme",
    "secret",
    "password",
    "ragflow_dev_password",
}

APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
_IS_TEST_ENV = os.getenv("RAGFLOW_OFFLINE_TESTS") == "1" or APP_ENV == "test" or "PYTEST_CURRENT_TEST" in os.environ

_raw_jwt = os.getenv("JWT_SECRET", "").strip()
if not _raw_jwt and _IS_TEST_ENV:
    _raw_jwt = secrets.token_urlsafe(32)

_raw_gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
if _raw_gemini_key in {"your_gemini_api_key_here", "changeme"}:
    _raw_gemini_key = ""


class Settings(BaseModel):
    app_env: str = APP_ENV
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./ragflow.db")
    jwt_secret: SecretStr = SecretStr(_raw_jwt)
    gemini_api_key: SecretStr = SecretStr(_raw_gemini_key)
    neo4j_password: SecretStr = SecretStr(os.getenv("NEO4J_PASSWORD", "").strip())
    langfuse_secret_key: SecretStr = SecretStr(os.getenv("LANGFUSE_SECRET_KEY", "").strip())


settings = Settings()


def validate_startup_secrets(jwt_secret: str | None = None, app_env: str | None = None) -> None:
    """Refuse startup when JWT_SECRET is missing, weak, or a known placeholder."""
    env = (app_env or APP_ENV).strip().lower()
    if env == "test" or os.getenv("RAGFLOW_OFFLINE_TESTS") == "1":
        return
    secret = (settings.jwt_secret.get_secret_value() if jwt_secret is None else jwt_secret).strip()
    if secret.lower() in WEAK_SECRETS or len(secret) < 32:
        raise RuntimeError(
            "Weak or missing JWT_SECRET. Generate a strong secret (>=32 chars) via `python scripts/generate_env.py`."
        )


class SecretRedactingFilter(logging.Filter):
    """Redact configured secrets and Bearer/API tokens from log records."""

    _TOKEN_RE = re.compile(r"(Bearer\s+[A-Za-z0-9\-._~+/]+=*|AIza[0-9A-Za-z\-_]{20,})")

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        for secret_val in (
            settings.jwt_secret.get_secret_value(),
            settings.gemini_api_key.get_secret_value(),
            settings.neo4j_password.get_secret_value(),
            settings.langfuse_secret_key.get_secret_value(),
        ):
            if secret_val and len(secret_val) >= 6 and secret_val in msg:
                msg = msg.replace(secret_val, "[REDACTED]")
        msg = self._TOKEN_RE.sub("[REDACTED]", msg)
        record.msg = msg
        record.args = ()
        return True


def install_log_redaction() -> None:
    root = logging.getLogger()
    if not any(isinstance(f, SecretRedactingFilter) for f in root.filters):
        root.addFilter(SecretRedactingFilter())


install_log_redaction()

DATABASE_URL = settings.database_url
JWT_SECRET = settings.jwt_secret.get_secret_value()
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", "10485760"))
REDIS_URL = os.getenv("REDIS_URL", "")
QDRANT_URL = os.getenv("QDRANT_URL", "")
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_PASSWORD = settings.neo4j_password.get_secret_value()
GEMINI_API_KEY = settings.gemini_api_key.get_secret_value()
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
LANGFUSE_SECRET_KEY = settings.langfuse_secret_key.get_secret_value()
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
