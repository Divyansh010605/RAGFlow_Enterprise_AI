"""Hybrid retrieval adapter: Qdrant dense vector search + local BM25/cosine with RRF and windowing."""
from collections import Counter
from math import log, sqrt
import re
from .colpali import search_colpali
from .config import RERANKER_TOP_N
from .database import connection
from .enterprise import search_qdrant
from .reranker import rerank_candidates


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9_]+", text.lower())


def _split_oversized_block(block: str, size: int, overlap: int) -> list[str]:
    """Split a single block larger than `size` on newlines/sentences before falling back to chars."""
    if len(block) <= size:
        return [block]
    sentences = re.split(r"(?<=[.!?])\s+|\n+", block)
    pieces: list[str] = []
    current = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > size:
            if current:
                pieces.append(current)
                current = ""
            step = max(1, size - overlap)
            for i in range(0, len(sent), step):
                pieces.append(sent[i : i + size])
            continue
        candidate = f"{current} {sent}".strip() if current else sent
        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                pieces.append(current)
            current = sent
    if current:
        pieces.append(current)
    return pieces


def chunk(text: str, size: int = 900, overlap: int = 120) -> list[str]:
    """Structure-aware chunking that respects headings/paragraphs before character limits, with overlap."""
    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []

    # Split on markdown headings or blank-line paragraph boundaries
    raw_blocks = re.split(r"\n\s*\n+|\n(?=#{1,6}\s)", normalized)
    blocks: list[str] = []
    for raw in raw_blocks:
        cleaned = " ".join(raw.split())
        if cleaned:
            blocks.extend(_split_oversized_block(cleaned, size, overlap))

    if not blocks:
        return []

    chunks: list[str] = []
    current = ""
    for block in blocks:
        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= size:
            current = candidate
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap:] if overlap > 0 and len(current) > overlap else current
                # Align tail to word boundary when possible
                if " " in tail and len(current) > overlap:
                    tail = tail.split(" ", 1)[1]
                prefixed = f"{tail} {block}".strip() if tail and overlap > 0 else block
                current = prefixed if len(prefixed) <= size else block
            else:
                current = block
    if current:
        chunks.append(current)
    return chunks


def chunk_blocks(blocks: list[dict], size: int = 900, overlap: int = 120) -> list[dict]:
    """Chunk structured document blocks while keeping tables whole and preserving metadata."""
    out: list[dict] = []
    for block in blocks:
        txt = (block.get("text") or "").strip()
        if not txt:
            continue
        meta = {
            "kind": block.get("kind", "paragraph"),
            "section_path": block.get("section_path", ""),
            "page": block.get("page"),
        }
        if block.get("ocr_confidence") is not None:
            meta["ocr_confidence"] = block["ocr_confidence"]
        if meta["kind"] == "table":
            out.append({"text": txt, "metadata": meta})
        else:
            for piece in chunk(txt, size=size, overlap=overlap):
                out.append({"text": piece, "metadata": meta})
    return out


def _sparse_search(query: str, user_id: str, limit: int = 10) -> list[dict]:
    terms = tokens(query)
    if not terms:
        return []
    with connection() as conn:
        rows = conn.execute(
            """SELECT c.id, c.text, c.ordinal, d.id AS document_id, d.filename
               FROM chunks c JOIN documents d ON c.document_id = d.id
               WHERE d.user_id = ? AND d.status = 'ready'""",
            (user_id,),
        ).fetchall()
    docs = [tokens(r["text"]) for r in rows]
    total = len(docs) or 1
    df = Counter(word for words in docs for word in set(words))
    q = Counter(terms)
    scored = []
    for row, words in zip(rows, docs):
        counts = Counter(words)
        bm25 = sum(
            (counts[t] / (len(words) or 1)) * (log((total + 1) / (df[t] + 1)) + 1.0)
            for t in q
            if counts[t] > 0
        )
        dot = sum(q[t] * counts[t] for t in q)
        denom = sqrt(sum(v * v for v in q.values())) * sqrt(sum(v * v for v in counts.values()))
        score = bm25 + (dot / denom if denom else 0)
        if score > 0:
            scored.append(
                {
                    "chunk_id": row["id"],
                    "document_id": row["document_id"],
                    "filename": row["filename"],
                    "ordinal": row["ordinal"],
                    "text": row["text"],
                    "score": round(score, 3),
                }
            )
    return sorted(scored, key=lambda x: x["score"], reverse=True)[:limit]


def rrf_fuse(
    dense_results: list[dict],
    sparse_results: list[dict],
    k: int = 60,
    limit: int = 5,
) -> list[dict]:
    """Reciprocal Rank Fusion over dense Qdrant and sparse BM25 results."""
    if not dense_results:
        return sparse_results[:limit]
    if not sparse_results:
        return dense_results[:limit]

    fused: dict[str, dict] = {}
    rrf_scores: dict[str, float] = {}

    for rank, item in enumerate(dense_results, start=1):
        cid = str(item.get("chunk_id") or f"{item.get('document_id')}:{item.get('ordinal')}")
        fused.setdefault(cid, dict(item))
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)

    for rank, item in enumerate(sparse_results, start=1):
        cid = str(item.get("chunk_id") or f"{item.get('document_id')}:{item.get('ordinal')}")
        fused.setdefault(cid, dict(item))
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (k + rank)

    ordered = sorted(fused.items(), key=lambda pair: rrf_scores[pair[0]], reverse=True)[:limit]
    results = []
    for cid, item in ordered:
        item["score"] = round(rrf_scores[cid], 4)
        results.append(item)
    return results


def _expand_neighbors(results: list[dict], user_id: str) -> list[dict]:
    """Attach neighboring chunks (ordinal - 1, ordinal + 1) around top hits for richer context."""
    if not results:
        return results
    doc_ids = {r["document_id"] for r in results if r.get("document_id") is not None}
    if not doc_ids:
        return results

    with connection() as conn:
        placeholders = ",".join("?" for _ in doc_ids)
        rows = conn.execute(
            f"""SELECT c.document_id, c.ordinal, c.text
                FROM chunks c JOIN documents d ON c.document_id = d.id
                WHERE d.user_id = ? AND d.status = 'ready' AND c.document_id IN ({placeholders})""",
            (user_id, *doc_ids),
        ).fetchall()

    lookup = {(r["document_id"], r["ordinal"]): r["text"] for r in rows}
    expanded: list[dict] = []
    for item in results:
        doc_id = item.get("document_id")
        ord_idx = item.get("ordinal")
        if doc_id is None or ord_idx is None:
            expanded.append(item)
            continue
        parts = []
        prev_txt = lookup.get((doc_id, ord_idx - 1))
        if prev_txt:
            parts.append(prev_txt)
        parts.append(item.get("text", ""))
        next_txt = lookup.get((doc_id, ord_idx + 1))
        if next_txt:
            parts.append(next_txt)
        updated = dict(item)
        updated["text"] = "\n".join(p for p in parts if p)
        expanded.append(updated)
    return expanded


def search(query: str, user_id: str, limit: int = 5, use_reranker: bool | None = None) -> list[dict]:
    """Hybrid search combining Qdrant dense vectors, optional ColPali visual hits, and BM25/cosine via RRF."""
    candidate_pool = max(limit * 2, RERANKER_TOP_N)
    sparse_hits = _sparse_search(query, user_id, limit=candidate_pool)
    dense_hits = search_qdrant(query, user_id, limit=candidate_pool)
    visual_hits = search_colpali(query, user_id, limit=candidate_pool)
    combined_dense = rrf_fuse(dense_hits, visual_hits, limit=candidate_pool) if visual_hits else dense_hits
    fused = rrf_fuse(combined_dense, sparse_hits, limit=candidate_pool)
    reranked = rerank_candidates(query, fused, top_k=limit, enabled=use_reranker)
    return _expand_neighbors(reranked, user_id)
