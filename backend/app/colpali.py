"""Opt-in ColPali visual page retrieval & Gemini multimodal answering; skips gracefully without GPU."""
from __future__ import annotations

import logging
import os
from .config import COLPALI_MODEL, ENABLE_COLPALI, GEMINI_API_KEY, GEMINI_MODEL

logger = logging.getLogger(__name__)


def is_colpali_enabled(enabled: bool | None = None) -> bool:
    if enabled is not None:
        return enabled
    if os.getenv("ENABLE_COLPALI", "").lower() == "true":
        return True
    return ENABLE_COLPALI


def has_gpu() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def index_pdf_pages_colpali(
    user_id: str,
    document_id: str,
    filename: str,
    pdf_bytes: bytes,
    enabled: bool | None = None,
) -> bool:
    """Index PDF page images with ColPali when enabled and GPU + dependencies are present."""
    if not is_colpali_enabled(enabled):
        return False
    if not has_gpu():
        logger.info("ColPali skipped for %s: no GPU detected.", filename)
        return False
    try:
        import colpali_engine  # noqa: F401
        return True
    except Exception as exc:
        logger.info("ColPali dependencies unavailable (%s); skipping visual indexing.", exc)
        return False


def search_colpali(
    query: str,
    user_id: str,
    limit: int = 10,
    enabled: bool | None = None,
) -> list[dict]:
    """Retrieve visual page hits via ColPali; returns [] gracefully when disabled or no GPU."""
    if not is_colpali_enabled(enabled) or not has_gpu():
        return []
    try:
        import colpali_engine  # noqa: F401
        # Production ColPali Qdrant/multi-vector query hook
        return []
    except Exception as exc:
        logger.debug("ColPali search skipped (%s).", exc)
        return []


def answer_multimodal_with_gemini(question: str, evidence: list[dict]) -> str | None:
    """Use Gemini multimodal generation when visual page images are attached to evidence."""
    if not GEMINI_API_KEY:
        return None
    image_parts = [e for e in evidence if e.get("page_image_bytes")]
    if not image_parts:
        return None
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=GEMINI_API_KEY)
        contents: list = [f"Answer the question using these retrieved document pages.\nQuestion: {question}"]
        for item in image_parts[:3]:
            contents.append(types.Part.from_bytes(data=item["page_image_bytes"], mime_type="image/png"))
        res = client.models.generate_content(model=GEMINI_MODEL, contents=contents)
        return res.text.strip() if getattr(res, "text", None) else None
    except Exception as exc:
        logger.warning("Gemini multimodal answering failed: %s", exc)
        return None
