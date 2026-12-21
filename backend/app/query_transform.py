"""Query transformation: history-aware rewrite, multi-query expansion, and HyDE with Redis caching."""
from __future__ import annotations

from hashlib import sha256
import os
import re
from .config import ENABLE_QUERY_TRANSFORM, QUERY_TRANSFORM_DEFAULT
from .enterprise import cache, generate_text_with_llm

_COREFERENCE_WORDS = ("it", "that", "those", "them", "they", "this", "same", "also", "more", "its", "their")


def select_strategy(query: str, history: list[dict] | None = None) -> str:
    """Select optimal query transformation strategy based on query & conversation history."""
    q = query.lower().strip()
    tokens = re.findall(r"\b[a-z]+\b", q)
    if history and any(w in tokens for w in _COREFERENCE_WORDS):
        return "rewrite"
    if len(query) > 100 or " and " in q or "?" in q[:-1]:
        return "multi_query"
    if q.startswith(("how ", "why ", "explain ", "describe ", "what is ")):
        return "hyde"
    return "none"


def rewrite_with_history(query: str, history: list[dict] | None = None) -> str:
    if not history:
        return query
    hist_text = "\n".join(
        f"{m.get('role', 'user')}: {str(m.get('content', ''))[:200]}" for m in history[-4:]
    )
    llm_out = generate_text_with_llm(
        f"Conversation history:\n{hist_text}\n\nFollow-up query: {query}\n\nRewrite the follow-up as a standalone search query.",
        "Rewrite follow-up queries to be self-contained for search. Output only the rewritten query.",
        temperature=0.0,
    )
    if llm_out:
        return llm_out.strip().splitlines()[0]

    # Deterministic offline rewrite: append key nouns/terms from last user turn
    last_user = next((m.get("content", "") for m in reversed(history) if m.get("role") == "user"), "")
    keywords = [w for w in re.findall(r"[a-zA-Z0-9_]{4,}", str(last_user)) if w.lower() not in {"what", "which", "where", "when", "that", "this"}]
    if keywords:
        return f"{query} ({' '.join(keywords[:5])})"
    return query


def expand_multi_query(query: str) -> list[str]:
    llm_out = generate_text_with_llm(
        f"Generate 3 concise search query variations for: {query}\nOutput one per line.",
        "You generate diverse search queries for enterprise document retrieval. Output only 3 lines.",
        temperature=0.2,
    )
    if llm_out:
        variants = [line.strip("-•0123456789. ").strip() for line in llm_out.splitlines() if line.strip()]
        if variants:
            return list(dict.fromkeys([query] + variants[:3]))

    # Deterministic offline decomposition
    parts = [p.strip() for p in re.split(r"\band\b|\bor\b|,", query, flags=re.IGNORECASE) if len(p.strip()) > 3]
    clean_terms = " ".join(re.findall(r"[a-zA-Z0-9_]{3,}", query))
    variants = [query]
    for p in parts[:2]:
        if p.lower() != query.lower():
            variants.append(p)
    if clean_terms and clean_terms.lower() != query.lower():
        variants.append(clean_terms)
    return list(dict.fromkeys(variants))[:3]


def generate_hyde(query: str) -> str:
    llm_out = generate_text_with_llm(
        f"Write a concise, factual 2-sentence passage that directly answers: {query}",
        "Generate a hypothetical document excerpt for dense retrieval. Keep it concise and factual.",
        temperature=0.2,
    )
    if llm_out:
        return llm_out.strip()
    # Deterministic offline HyDE-style declarative reformulation
    cleaned = re.sub(r"^(how|why|what|explain|describe)\s+(is|are|does|do|can|to)?\s*", "", query.strip(), flags=re.IGNORECASE).rstrip("?")
    return f"{query} {cleaned} policy architecture configuration details."


def transform_query(
    query: str,
    history: list[dict] | None = None,
    strategy: str | None = None,
    enabled: bool | None = None,
) -> dict:
    """Apply query transformation with Redis caching."""
    is_enabled = ENABLE_QUERY_TRANSFORM if enabled is None else enabled
    if os.getenv("ENABLE_QUERY_TRANSFORM", "").lower() == "false" and enabled is None:
        is_enabled = False
    if not is_enabled:
        return {"strategy": "none", "queries": [query], "cached": False}

    chosen = strategy or QUERY_TRANSFORM_DEFAULT
    if chosen == "auto":
        chosen = select_strategy(query, history)

    hist_sig = "|".join(str(m.get("content", ""))[:80] for m in (history or [])[-4:])
    key_hash = sha256(f"{chosen}:{query}:{hist_sig}".encode("utf-8")).hexdigest()[:24]
    cache_key = f"qtransform:{key_hash}"
    cached = cache.get(cache_key)
    if cached:
        return {**cached, "cached": True}

    if chosen == "rewrite":
        queries = [rewrite_with_history(query, history)]
    elif chosen == "multi_query":
        queries = expand_multi_query(query)
    elif chosen == "hyde":
        queries = [query, generate_hyde(query)]
    else:
        queries = [query]

    result = {"strategy": chosen, "queries": queries}
    cache.put(cache_key, result, ttl=900)
    return {**result, "cached": False}
