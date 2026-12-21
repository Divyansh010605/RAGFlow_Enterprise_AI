"""Swappable cross-encoder reranker with graceful RRF fallback."""
from __future__ import annotations

import logging
import os
from typing import Protocol
from .config import ENABLE_RERANKER, RERANKER_MODEL

logger = logging.getLogger(__name__)


class BaseReranker(Protocol):
    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]: ...


class CrossEncoderReranker:
    """BGE cross-encoder reranker (BAAI/bge-reranker-base) via sentence-transformers."""

    def __init__(self, model_name: str = RERANKER_MODEL):
        self.model_name = model_name
        self._model = None
        self._failed = False

    def _load(self):
        if self._model is not None or self._failed:
            return self._model
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name)
        except Exception as exc:
            logger.warning("Reranker '%s' unavailable (%s) — falling back to RRF order.", self.model_name, exc)
            self._failed = True
            self._model = None
        return self._model

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not candidates:
            return []
        model = self._load()
        if model is None:
            return candidates[:top_k]
        try:
            pairs = [(query, c.get("text", "")) for c in candidates]
            scores = model.predict(pairs)
            scored = []
            for item, sc in zip(candidates, scores):
                updated = dict(item)
                updated["rerank_score"] = round(float(sc), 4)
                scored.append(updated)
            scored.sort(key=lambda x: x["rerank_score"], reverse=True)
            return scored[:top_k]
        except Exception as exc:
            logger.warning("Reranker inference failed (%s) — falling back to RRF order.", exc)
            return candidates[:top_k]


class PassthroughReranker:
    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        return candidates[:top_k]


_default_reranker: BaseReranker | None = None


def get_reranker() -> BaseReranker:
    global _default_reranker
    if _default_reranker is None:
        _default_reranker = CrossEncoderReranker()
    return _default_reranker


def set_reranker(reranker: BaseReranker | None) -> None:
    """Allow swapping the reranker implementation (e.g. Cohere/BGE/mock)."""
    global _default_reranker
    _default_reranker = reranker


def rerank_candidates(
    query: str,
    candidates: list[dict],
    top_k: int = 6,
    enabled: bool | None = None,
) -> list[dict]:
    if not candidates:
        return []
    is_enabled = ENABLE_RERANKER if enabled is None else enabled
    if os.getenv("ENABLE_RERANKER", "").lower() == "true" and enabled is None:
        is_enabled = True
    if not is_enabled:
        return candidates[:top_k]
    return get_reranker().rerank(query, candidates, top_k=top_k)
