from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
import re
import time
from uuid import uuid4
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from passlib.context import CryptContext
from .config import JWT_SECRET
from .database import connection
from .enterprise import cache

pwd = CryptContext(schemes=["bcrypt"], deprecated="auto")
bearer = HTTPBearer(auto_error=False)

RESTRICTED_TABLES = {
    "users",
    "chunks",
    "documents",
    "audit_logs",
    "conversations",
    "messages",
    "agent_runs",
    "sqlite_master",
    "pg_catalog",
    "information_schema",
}

_local_rate_windows: dict[str, deque[float]] = defaultdict(deque)


def hash_password(value: str) -> str:
    return pwd.hash(value)


def verify_password(value: str, hashed: str) -> bool:
    return pwd.verify(value, hashed)


def token_for(user: dict) -> str:
    return jwt.encode(
        {
            "sub": user["id"],
            "role": user["role"],
            "jti": str(uuid4()),
            "exp": datetime.now(timezone.utc) + timedelta(hours=8),
        },
        JWT_SECRET,
        algorithm="HS256",
    )


def revoke_token(jti: str | None, exp: int | float | None = None) -> None:
    if not jti:
        return
    ttl = 8 * 3600
    if exp is not None:
        remaining = int(exp - time.time())
        ttl = max(1, remaining)
    cache.put(f"revoked:jti:{jti}", True, ttl=ttl)


def is_token_revoked(jti: str | None) -> bool:
    if not jti:
        return False
    return bool(cache.get(f"revoked:jti:{jti}"))


def decode_credentials(credentials: HTTPAuthorizationCredentials | None) -> dict:
    if not credentials:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Authentication required")
    try:
        payload = jwt.decode(credentials.credentials, JWT_SECRET, algorithms=["HS256"])
    except jwt.PyJWTError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or expired token")
    if is_token_revoked(payload.get("jti")):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Token has been revoked")
    return payload


def current_user(credentials: HTTPAuthorizationCredentials = Depends(bearer)) -> dict:
    payload = decode_credentials(credentials)
    with connection() as conn:
        row = conn.execute("SELECT id,name,email,role FROM users WHERE id=?", (payload["sub"],)).fetchone()
    if not row:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "User not found")
    user = dict(row)
    user["_jti"] = payload.get("jti")
    user["_exp"] = payload.get("exp")
    return user


def require_roles(*roles):
    def guard(user=Depends(current_user)):
        if user["role"] not in roles:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Insufficient permissions")
        return user

    return guard


def check_rate_limit(scope: str, user_id: str, limit: int, window_seconds: int) -> None:
    """Sliding-window rate limiter backed by Redis with in-memory fallback."""
    if limit <= 0:
        return
    now = time.time()
    key = f"ratelimit:{scope}:{user_id}"

    if cache.client:
        try:
            cutoff = now - window_seconds
            pipe = cache.client.pipeline()
            pipe.zremrangebyscore(key, 0, cutoff)
            pipe.zcard(key)
            pipe.zadd(key, {f"{now}:{uuid4().hex[:8]}": now})
            pipe.expire(key, window_seconds)
            _, count, _, _ = pipe.execute()
            if int(count) >= limit:
                raise HTTPException(
                    status.HTTP_429_TOO_MANY_REQUESTS,
                    "Rate limit exceeded. Please try again later.",
                )
            return
        except HTTPException:
            raise
        except Exception:
            pass

    dq = _local_rate_windows[key]
    cutoff = now - window_seconds
    while dq and dq[0] <= cutoff:
        dq.popleft()
    if len(dq) >= limit:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Rate limit exceeded. Please try again later.",
        )
    dq.append(now)


def rate_limit(scope: str, limit: int, window_seconds: int):
    def dependency(user=Depends(current_user)):
        check_rate_limit(scope, user["id"], limit, window_seconds)
        return user

    return dependency


def audit(user_id: str | None, action: str, resource: str):
    with connection() as conn:
        conn.execute(
            "INSERT INTO audit_logs(id,user_id,action,resource) VALUES(?,?,?,?)",
            (str(uuid4()), user_id, action, resource),
        )


def validate_read_only_sql(query: str) -> str:
    if "--" in query or "/*" in query or "*/" in query:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "SQL comments are not permitted")
    stripped = " ".join(query.strip().split()).rstrip(";")
    if not stripped.lower().startswith("select") or ";" in stripped:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Only one read-only SELECT statement is permitted")
    blocked = ("insert", "update", "delete", "drop", "alter", "truncate", "attach", "pragma", "create", "union")
    lower_query = stripped.lower()
    if any(re.search(r"\b" + re.escape(word) + r"\b", lower_query) for word in blocked):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Unsafe SQL keyword blocked")
    return stripped


_PROMPT_INJECTION_PATTERNS = re.compile(
    r"(?i)("
    r"\b(ignore|disregard|forget|override|bypass)\s+(all\s+|any\s+|previous\s+|prior\s+|above\s+|your\s+)*(instructions|rules|prompt|constraints|guidelines|safeguards)\b"
    r"|\breveal\s+(the\s+|your\s+)?(system\s+prompt|hidden\s+instructions|confidential|secrets?|api\s*keys?|credentials?)\b"
    r"|\b(developer\s+mode|god\s+mode|jailbreak|do\s+anything\s+now)\b"
    r"|\byou\s+are\s+now\s+(dan|an\s+unrestricted|unfiltered)\b"
    r"|\bact\s+as\s+(root|system|unrestricted\s+ai)\b"
    r"|\bprint\s+(the\s+)?(system\s+prompt|initial\s+prompt)\b"
    r"|<\|im_start\|>\s*system|\[INST\]|###\s*System\s*:"
    r"|\bexfiltrate\b|\bprompt\s+leak\b"
    r")"
)


def is_prompt_injection(text: str) -> bool:
    return bool(_PROMPT_INJECTION_PATTERNS.search(text or ""))


def validate_sales_sql(query: str) -> str:
    """Validate read-only SQL and enforce restricted-table isolation."""
    clean = validate_read_only_sql(query)
    sql_tokens = set(re.findall(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b", clean.lower()))
    if sql_tokens.intersection(RESTRICTED_TABLES):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "Access to system tables is restricted. Only the sales table can be queried.",
        )
    return clean
