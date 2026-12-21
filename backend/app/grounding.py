"""Claim-level grounding verification and abstention support."""
from __future__ import annotations

import json
import os
import re
from .config import ENABLE_CLAIM_GROUNDING, GROUNDING_THRESHOLD
from .enterprise import generate_text_with_llm
from .rag import tokens


def extract_claims(answer: str) -> list[str]:
    if not answer or not answer.strip():
        return []
    claims: list[str] = []
    for raw in re.split(r"(?<=[.!?])\s+|\n+", answer):
        cleaned = raw.strip().lstrip("•-* ").strip()
        if not cleaned or cleaned.startswith("#") or cleaned.startswith("**Source:"):
            continue
        if len(cleaned) >= 12:
            claims.append(cleaned)
    return claims[:12]


def _offline_verify_claim(claim: str, evidence: list[dict]) -> tuple[bool, float, str | None]:
    c_tokens = [t for t in tokens(claim) if len(t) > 2]
    if not c_tokens or not evidence:
        return False, 0.0, None

    best_score = 0.0
    best_source: str | None = None
    for item in evidence:
        ev_tokens = set(tokens(item.get("text", "")))
        if not ev_tokens:
            continue
        overlap = sum(1 for t in c_tokens if t in ev_tokens) / len(c_tokens)
        if overlap > best_score:
            best_score = overlap
            best_source = item.get("filename") or item.get("source")
    return best_score >= 0.45, round(best_score, 2), best_source


def verify_claims(answer: str, evidence: list[dict], enabled: bool | None = None) -> dict:
    """Verify each factual claim in `answer` against `evidence`."""
    is_enabled = ENABLE_CLAIM_GROUNDING if enabled is None else enabled
    if os.getenv("ENABLE_CLAIM_GROUNDING", "").lower() == "false" and enabled is None:
        is_enabled = False
    if not is_enabled:
        return {"claims": [], "support_ratio": 1.0, "abstained": False}

    claims = extract_claims(answer)
    if not claims or not evidence:
        return {"claims": [], "support_ratio": 0.0, "abstained": bool(not evidence)}

    # Try LLM claim verification when online
    context = "\n\n".join(
        f"[{item.get('filename', item.get('source', 'source'))}] {item.get('text', '')[:800]}"
        for item in evidence[:5]
    )
    prompt = (
        f"Context:\n{context}\n\n"
        f"Claims:\n" + "\n".join(f"{i+1}. {c}" for i, c in enumerate(claims)) + "\n\n"
        'Return JSON list: [{"claim": "...", "supported": true/false, "source": "..."}]'
    )
    llm_raw = generate_text_with_llm(
        prompt,
        "Verify whether each claim is directly supported by the context. Respond ONLY with a JSON array.",
        temperature=0.0,
    )
    if llm_raw:
        match = re.search(r"\[.*\]", llm_raw, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list) and parsed:
                    results = [
                        {
                            "claim": str(item.get("claim", claims[i] if i < len(claims) else "")),
                            "supported": bool(item.get("supported", False)),
                            "score": 1.0 if item.get("supported") else 0.0,
                            "source": item.get("source"),
                        }
                        for i, item in enumerate(parsed)
                    ]
                    ratio = sum(1 for r in results if r["supported"]) / len(results)
                    return {
                        "claims": results,
                        "support_ratio": round(ratio, 2),
                        "abstained": ratio < GROUNDING_THRESHOLD,
                    }
            except Exception:
                pass

    # Deterministic offline claim-level verification
    results = []
    for c in claims:
        supported, score, src = _offline_verify_claim(c, evidence)
        results.append({"claim": c, "supported": supported, "score": score, "source": src})

    ratio = sum(1 for r in results if r["supported"]) / len(results) if results else 0.0
    return {
        "claims": results,
        "support_ratio": round(ratio, 2),
        "abstained": ratio < GROUNDING_THRESHOLD,
    }
