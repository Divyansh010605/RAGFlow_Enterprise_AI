import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from .config import DATABASE_URL

_memory_keeper: sqlite3.Connection | None = None


def _get_database_url() -> str:
    return os.getenv("DATABASE_URL", DATABASE_URL)


def is_postgres(url: str | None = None) -> bool:
    target = (url or _get_database_url()).strip().lower()
    return target.startswith(("postgresql://", "postgres://"))


def db_path() -> str:
    raw = _get_database_url()
    if raw.startswith("sqlite:///"):
        value = raw.removeprefix("sqlite:///")
    else:
        value = raw
    if value == ":memory:" or value.startswith("file::memory:") or "mode=memory" in value:
        return "file:ragflow_mem?mode=memory&cache=shared"
    Path(value).parent.mkdir(parents=True, exist_ok=True)
    return value


def _translate_sql(sql: str, postgres: bool) -> str:
    """Translate SQLite-style placeholders and INSERT OR IGNORE for PostgreSQL."""
    if not postgres:
        return sql

    # Replace ? outside single-quoted string literals with %s
    parts: list[str] = []
    in_single_quote = False
    i = 0
    while i < len(sql):
        ch = sql[i]
        if ch == "'":
            if in_single_quote and i + 1 < len(sql) and sql[i + 1] == "'":
                parts.append("''")
                i += 2
                continue
            in_single_quote = not in_single_quote
            parts.append(ch)
        elif ch == "?" and not in_single_quote:
            parts.append("%s")
        else:
            parts.append(ch)
        i += 1
    translated = "".join(parts)

    # Convert INSERT OR IGNORE INTO ... VALUES (...) -> INSERT INTO ... VALUES (...) ON CONFLICT DO NOTHING
    if re.search(r"(?i)\bINSERT\s+OR\s+IGNORE\s+INTO\b", translated):
        translated = re.sub(r"(?i)\bINSERT\s+OR\s+IGNORE\s+INTO\b", "INSERT INTO", translated, count=1)
        if "on conflict" not in translated.lower():
            translated = translated.rstrip().rstrip(";") + " ON CONFLICT DO NOTHING"
    return translated


class _PortableConnection:
    """Unified connection wrapper over sqlite3 and PostgreSQL (psycopg / psycopg2)."""

    def __init__(self, raw_conn: Any, postgres: bool):
        self._conn = raw_conn
        self.postgres = postgres

    def execute(self, sql: str, params: tuple | list = ()):
        stmt = _translate_sql(sql, self.postgres)
        if self.postgres:
            cur = self._conn.cursor()
            cur.execute(stmt, tuple(params) if params else None)
            return cur
        return self._conn.execute(stmt, params)

    def executemany(self, sql: str, seq_of_params: list[tuple | list]):
        stmt = _translate_sql(sql, self.postgres)
        if self.postgres:
            cur = self._conn.cursor()
            cur.executemany(stmt, seq_of_params)
            return cur
        return self._conn.executemany(stmt, seq_of_params)

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


def _connect_postgres(url: str) -> Any:
    try:
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(url, row_factory=dict_row)
    except ImportError:
        import psycopg2
        from psycopg2.extras import RealDictCursor

        return psycopg2.connect(url, cursor_factory=RealDictCursor)


@contextmanager
def connection():
    url = _get_database_url()
    pg = is_postgres(url)
    if pg:
        raw_conn = _connect_postgres(url)
        conn = _PortableConnection(raw_conn, postgres=True)
    else:
        path = db_path()
        use_uri = path.startswith("file:")
        if use_uri:
            global _memory_keeper
            if _memory_keeper is None:
                _memory_keeper = sqlite3.connect(path, uri=True, check_same_thread=False)
                _memory_keeper.row_factory = sqlite3.Row
        raw_conn = sqlite3.connect(path, uri=use_uri, check_same_thread=False)
        raw_conn.row_factory = sqlite3.Row
        conn = _PortableConnection(raw_conn, postgres=False)

    try:
        yield conn
        conn.commit()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        raise
    finally:
        conn.close()


def _existing_columns(conn: _PortableConnection, table_name: str) -> set[str]:
    if conn.postgres:
        rows = conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = ?",
            (table_name,),
        ).fetchall()
        return {row["column_name"] for row in rows}
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {row[1] for row in rows}


_SCHEMA_STATEMENTS = [
    "CREATE TABLE IF NOT EXISTS users (id TEXT PRIMARY KEY, name TEXT NOT NULL, email TEXT UNIQUE NOT NULL, password_hash TEXT NOT NULL, role TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, filename TEXT NOT NULL, file_type TEXT NOT NULL, content TEXT NOT NULL, status TEXT NOT NULL, content_hash TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE IF NOT EXISTS chunks (id TEXT PRIMARY KEY, document_id TEXT NOT NULL, text TEXT NOT NULL, ordinal INTEGER NOT NULL, metadata TEXT DEFAULT '{}')",
    "CREATE TABLE IF NOT EXISTS conversations (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, title TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE IF NOT EXISTS messages (id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE IF NOT EXISTS agent_runs (id TEXT PRIMARY KEY, user_id TEXT NOT NULL, query TEXT NOT NULL, status TEXT NOT NULL, latency_ms INTEGER, agent_id TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE IF NOT EXISTS audit_logs (id TEXT PRIMARY KEY, user_id TEXT, action TEXT NOT NULL, resource TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE IF NOT EXISTS sales (region TEXT NOT NULL, quarter TEXT NOT NULL, revenue REAL NOT NULL, manager TEXT NOT NULL, PRIMARY KEY (region, quarter))",
    "CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id)",
    "CREATE INDEX IF NOT EXISTS idx_documents_user ON documents(user_id)",
    "CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages(conversation_id)",
    "CREATE INDEX IF NOT EXISTS idx_agent_runs_user ON agent_runs(user_id)",
]


def initialize() -> None:
    with connection() as conn:
        for stmt in _SCHEMA_STATEMENTS:
            conn.execute(stmt)

        # Safe additive migrations for existing databases
        if "agent_id" not in _existing_columns(conn, "agent_runs"):
            conn.execute("ALTER TABLE agent_runs ADD COLUMN agent_id TEXT")
        if "content_hash" not in _existing_columns(conn, "documents"):
            conn.execute("ALTER TABLE documents ADD COLUMN content_hash TEXT")
        if "metadata" not in _existing_columns(conn, "chunks"):
            conn.execute("ALTER TABLE chunks ADD COLUMN metadata TEXT DEFAULT '{}'")

        conn.execute("CREATE INDEX IF NOT EXISTS idx_documents_user_hash ON documents(user_id, content_hash)")

        if not conn.execute("SELECT 1 FROM sales LIMIT 1").fetchone():
            conn.executemany(
                "INSERT INTO sales(region, quarter, revenue, manager) VALUES (?, ?, ?, ?)",
                [
                    ("North", "Q3", 82000, "Asha Patel"),
                    ("South", "Q3", 94000, "Rahul Shah"),
                    ("West", "Q3", 76000, "Meera Singh"),
                ],
            )
