"""Production service adapters with graceful local fallback for offline development."""
import json
import logging
from typing import Any
from .config import (
    GEMINI_API_KEY,
    GEMINI_EMBEDDING_MODEL,
    GEMINI_MODEL,
    NEO4J_PASSWORD,
    NEO4J_URI,
    QDRANT_COLLECTION,
    QDRANT_URL,
    REDIS_URL,
)
from .observability import LLM_FALLBACKS_TOTAL

logger = logging.getLogger(__name__)


class RedisCache:
    def __init__(self, max_local: int = 500):
        self.local: dict[str, Any] = {}
        self.max_local = max_local
        self.client = None
        if REDIS_URL:
            try:
                import redis

                self.client = redis.from_url(REDIS_URL, decode_responses=True)
                self.client.ping()
            except Exception as exc:
                logger.warning("Redis unavailable, falling back to in-process cache: %s", exc)
                self.client = None

    def get(self, key: str):
        if self.client:
            try:
                value = self.client.get(key)
                return json.loads(value) if value else None
            except Exception:
                pass
        return self.local.get(key)

    def put(self, key: str, value: Any, ttl: int = 900) -> None:
        if self.client:
            try:
                self.client.setex(key, ttl, json.dumps(value))
                return
            except Exception:
                pass
        if len(self.local) >= self.max_local:
            oldest = next(iter(self.local), None)
            if oldest:
                del self.local[oldest]
        self.local[key] = value

    def delete(self, key: str) -> None:
        if self.client:
            try:
                self.client.delete(key)
            except Exception:
                pass
        self.local.pop(key, None)

    def invalidate_user(self, user_id: str) -> int:
        """Invalidate all cached answers belonging to a specific user."""
        prefix = f"answer:{user_id}:"
        removed = 0
        if self.client:
            try:
                keys = list(self.client.scan_iter(match=f"{prefix}*"))
                if keys:
                    removed += int(self.client.delete(*keys))
            except Exception as exc:
                logger.warning("Redis cache invalidation failed for user %s: %s", user_id, exc)
        local_keys = [k for k in self.local if k.startswith(prefix)]
        for k in local_keys:
            del self.local[k]
            removed += 1
        return removed


cache = RedisCache()


def _format_history(history: list[dict] | None) -> str:
    if not history:
        return ""
    lines = []
    for msg in history[-8:]:
        role = "User" if msg.get("role") == "user" else "Assistant"
        content = str(msg.get("content", "")).strip()
        if content:
            lines.append(f"{role}: {content[:600]}")
    return "\n".join(lines)


def generate_text_with_llm(
    prompt: str,
    system_instruction: str,
    temperature: float = 0.2,
) -> str | None:
    """Invoke Gemini with automatic model fallback; returns None when offline or on failure."""
    if not GEMINI_API_KEY:
        LLM_FALLBACKS_TOTAL.inc()
        return None

    models_to_try = [GEMINI_MODEL, "gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"]
    models_to_try = list(dict.fromkeys([m for m in models_to_try if m]))

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=GEMINI_API_KEY)
        for model_name in models_to_try:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=temperature,
                    ),
                )
                if response.text:
                    return response.text
            except Exception as exc:
                logger.warning(
                    "LLM model '%s' failed (%s: %s). Trying fallback...",
                    model_name,
                    type(exc).__name__,
                    exc,
                )
    except Exception as exc:
        logger.error("LLM initialization failed (%s: %s) — falling back.", type(exc).__name__, exc)

    LLM_FALLBACKS_TOTAL.inc()
    return None


def answer_with_llm(
    question: str,
    evidence: list[dict],
    custom_system_prompt: str | None = None,
    history: list[dict] | None = None,
) -> str | None:
    """Grounded completion with automatic model fallback and optional multi-turn history."""
    if not GEMINI_API_KEY or not evidence:
        if not GEMINI_API_KEY:
            LLM_FALLBACKS_TOTAL.inc()
        return None

    context = "\n\n".join(
        f"[{item.get('filename', item.get('source', 'source'))}]\n{item.get('text', '')[:1200]}"
        for item in evidence[:6]
    )

    system_instruction = custom_system_prompt or (
        "You are RAGFlow Enterprise AI assistant. "
        "Read the provided evidence context and conversation history, and answer the user's question directly, clearly, and concisely in well-structured markdown. "
        "Synthesize and summarize the key facts to directly answer what was asked. "
        "Do NOT copy-paste raw chunk dumps or verbatim long passages from the evidence. "
        "If the evidence does not contain the answer, state clearly what information is available and what is missing. "
        "Always mention the source document names when stating facts."
    )

    history_block = _format_history(history)
    prompt_parts = []
    if history_block:
        prompt_parts.append(f"Conversation History:\n{history_block}")
    prompt_parts.append(f"User Question: {question}")
    prompt_parts.append(f"Evidence Context:\n{context}")

    return generate_text_with_llm("\n\n".join(prompt_parts), system_instruction, temperature=0.2)


# ── Embedding & Qdrant Vector Adapters ─────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]] | None:
    """Generate dense embeddings via google-genai when GEMINI_API_KEY is configured."""
    if not GEMINI_API_KEY or not texts:
        return None
    try:
        from google import genai

        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.embed_content(
            model=GEMINI_EMBEDDING_MODEL,
            contents=texts,
        )
        embeddings = getattr(response, "embeddings", None) or []
        vectors = [list(e.values) for e in embeddings if getattr(e, "values", None)]
        return vectors if len(vectors) == len(texts) else None
    except Exception as exc:
        logger.warning("Embedding generation failed (%s: %s) — falling back to sparse retrieval.", type(exc).__name__, exc)
        return None


_qdrant_client = None


def get_qdrant_client():
    global _qdrant_client
    if _qdrant_client is None and QDRANT_URL:
        try:
            from qdrant_client import QdrantClient

            _qdrant_client = QdrantClient(url=QDRANT_URL, timeout=5.0)
        except Exception as exc:
            logger.warning("Qdrant unavailable (%s: %s) — using local sparse retrieval.", type(exc).__name__, exc)
            _qdrant_client = None
    return _qdrant_client


def _ensure_qdrant_collection(client: Any, vector_size: int) -> bool:
    try:
        from qdrant_client.models import Distance, VectorParams

        if not client.collection_exists(QDRANT_COLLECTION):
            client.create_collection(
                collection_name=QDRANT_COLLECTION,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
            )
        return True
    except Exception as exc:
        logger.warning("Unable to ensure Qdrant collection: %s", exc)
        return False


def upsert_qdrant_chunks(user_id: str, document_id: str, filename: str, chunks: list[dict]) -> bool:
    """Index document chunks into Qdrant with tenant isolation metadata."""
    client = get_qdrant_client()
    if not client or not chunks:
        return False
    vectors = embed_texts([c["text"] for c in chunks])
    if not vectors:
        return False
    if not _ensure_qdrant_collection(client, len(vectors[0])):
        return False
    try:
        from qdrant_client.models import PointStruct

        points = [
            PointStruct(
                id=c["id"],
                vector=vec,
                payload={
                    "chunk_id": c["id"],
                    "user_id": user_id,
                    "document_id": document_id,
                    "filename": filename,
                    "ordinal": c["ordinal"],
                    "text": c["text"],
                },
            )
            for c, vec in zip(chunks, vectors)
        ]
        client.upsert(collection_name=QDRANT_COLLECTION, points=points)
        return True
    except Exception as exc:
        logger.warning("Qdrant upsert failed: %s", exc)
        return False


def search_qdrant(query: str, user_id: str, limit: int = 10) -> list[dict]:
    """Dense vector search in Qdrant with mandatory user_id tenant filter."""
    client = get_qdrant_client()
    if not client:
        return []
    vectors = embed_texts([query])
    if not vectors:
        return []
    try:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        tenant_filter = Filter(
            must=[FieldCondition(key="user_id", match=MatchValue(value=user_id))]
        )
        if hasattr(client, "query_points"):
            res = client.query_points(
                collection_name=QDRANT_COLLECTION,
                query=vectors[0],
                query_filter=tenant_filter,
                limit=limit,
                with_payload=True,
            )
            hits = getattr(res, "points", []) or []
        else:
            hits = client.search(
                collection_name=QDRANT_COLLECTION,
                query_vector=vectors[0],
                query_filter=tenant_filter,
                limit=limit,
            )
        results = []
        for hit in hits:
            payload = getattr(hit, "payload", None) or {}
            if payload.get("user_id") != user_id:
                continue
            results.append(
                {
                    "chunk_id": payload.get("chunk_id") or str(getattr(hit, "id", "")),
                    "document_id": payload.get("document_id"),
                    "filename": payload.get("filename", "unknown"),
                    "ordinal": payload.get("ordinal", 0),
                    "text": payload.get("text", ""),
                    "score": round(float(getattr(hit, "score", 0.0)), 4),
                }
            )
        return results
    except Exception as exc:
        logger.warning("Qdrant search failed: %s", exc)
        return []


def delete_qdrant_document(user_id: str, document_id: str) -> None:
    """Remove all Qdrant vectors for a deleted document."""
    client = get_qdrant_client()
    if not client:
        return
    try:
        from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

        client.delete(
            collection_name=QDRANT_COLLECTION,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[
                        FieldCondition(key="user_id", match=MatchValue(value=user_id)),
                        FieldCondition(key="document_id", match=MatchValue(value=document_id)),
                    ]
                )
            ),
        )
    except Exception as exc:
        logger.warning("Qdrant delete failed for document %s: %s", document_id, exc)


# ── Neo4j Graph Adapter ────────────────────────────────────────────────────────

_neo4j_driver = None


def get_neo4j_driver():
    global _neo4j_driver
    if _neo4j_driver is None and NEO4J_URI:
        try:
            from neo4j import GraphDatabase

            _neo4j_driver = GraphDatabase.driver(NEO4J_URI, auth=("neo4j", NEO4J_PASSWORD))
        except Exception as exc:
            logger.warning("Unable to initialize Neo4j driver: %s", exc)
            _neo4j_driver = None
    return _neo4j_driver


def cypher_read(query: str, parameters: dict | None = None) -> list[dict]:
    if not NEO4J_URI:
        return []
    normalized = " ".join(query.split()).lower()
    if not normalized.startswith("match") or any(
        word in normalized for word in ("create", "merge", "delete", "set", "drop", "call")
    ):
        raise ValueError("Only read-only MATCH Cypher queries are allowed")
    try:
        driver = get_neo4j_driver()
        if not driver:
            return []
        with driver.session() as session:
            return [record.data() for record in session.run(query, parameters or {})]
    except Exception as exc:
        logger.warning("Neo4j query failed: %s", exc)
        return []
