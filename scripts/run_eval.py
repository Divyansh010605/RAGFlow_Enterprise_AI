"""Evaluation & ablation runner for RAGFlow Enterprise AI.

Computes Recall@k, MRR, nDCG@k, and Faithfulness (RAGAS/DeepEval when available,
with deterministic offline grounding fallback) across ablation configurations.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Use isolated in-memory SQLite during eval runs unless caller overrides DATABASE_URL
os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:")

from app.database import connection, initialize  # noqa: E402
from app.evaluation import evaluate_retrieval  # noqa: E402
from app.rag import chunk, search, _sparse_search  # noqa: E402

EVAL_CORPUS = {
    "security_policy.md": (
        "# Enterprise Security Policy\n\n"
        "Enterprise audit logs are encrypted at rest and retained for 365 days for compliance.\n\n"
        "Incoming documents are screened for prompt injection patterns at ingestion and blocked with HTTP 422.\n\n"
        "Tenant isolation is enforced via a mandatory user_id filter on vector search, and SQL queries are restricted "
        "to read-only SELECT statements on the sales table.\n\n"
        "Each JWT includes a unique jti claim that is added to the revocation blocklist on POST /api/auth/logout, "
        "causing subsequent requests with that token to fail with HTTP 401."
    ),
    "architecture_guide.md": (
        "# RAGFlow Architecture Guide\n\n"
        "Documents are split using structure-aware chunking with 900 characters per chunk and 120 characters overlap, "
        "respecting paragraphs and headings before character limits.\n\n"
        "Dense retrieval uses gemini-embedding-001 embeddings indexed in Qdrant with COSINE distance, fused with "
        "BM25 sparse search via Reciprocal Rank Fusion (RRF).\n\n"
        "When Redis or Gemini API is unavailable, the platform gracefully falls back to an in-process cache, "
        "local BM25 search, and deterministic offline synthesis.\n\n"
        "Uploading checks SHA-256 hashes for deduplication, and uploading, deleting, or reindexing documents "
        "invalidates the user's cached answers."
    ),
    "user_manual.md": (
        "# User Manual\n\n"
        "The maximum file upload size is 10 MB (10485760 bytes). Supported formats include PDF, DOCX, TXT, CSV, XLSX, and Markdown."
    ),
    "observability_runbook.md": (
        "# Observability Runbook\n\n"
        "The /metrics endpoint exposes Prometheus metrics including agent_requests_total, "
        "agent_request_latency_seconds, ragflow_cache_hits_total, ragflow_cache_misses_total, "
        "ragflow_llm_fallbacks_total, and ragflow_documents_total."
    ),
}


def load_gold(path: Path) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def seed_eval_corpus(user_id: str) -> None:
    initialize()
    with connection() as conn:
        conn.execute("DELETE FROM chunks WHERE document_id IN (SELECT id FROM documents WHERE user_id=?)", (user_id,))
        conn.execute("DELETE FROM documents WHERE user_id=?", (user_id,))
        for filename, text in EVAL_CORPUS.items():
            did = str(uuid4())
            conn.execute(
                "INSERT INTO documents(id,user_id,filename,file_type,content,status,content_hash) VALUES(?,?,?,?,?,?,?)",
                (did, user_id, filename, ".md", text[:200], "ready", f"eval-{filename}"),
            )
            pieces = chunk(text)
            conn.executemany(
                "INSERT INTO chunks(id,document_id,text,ordinal) VALUES(?,?,?,?)",
                [(str(uuid4()), did, p, i) for i, p in enumerate(pieces)],
            )


def _is_relevant(hit: dict, item: dict) -> bool:
    if hit.get("filename") == item.get("expected_doc"):
        return True
    txt = hit.get("text", "").lower()
    kws = [k.lower() for k in item.get("expected_keywords", [])]
    return sum(1 for k in kws if k in txt) >= max(1, len(kws) // 2)


def compute_retrieval_metrics(hits: list[dict], item: dict, k: int = 5) -> dict:
    top_k = hits[:k]
    relevances = [1 if _is_relevant(h, item) else 0 for h in top_k]
    recall = 1.0 if any(relevances) else 0.0
    mrr = 0.0
    for idx, rel in enumerate(relevances, start=1):
        if rel:
            mrr = 1.0 / idx
            break
    dcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(relevances, start=1))
    ideal = sorted(relevances, reverse=True)
    idcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(ideal, start=1))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return {"recall": recall, "mrr": mrr, "ndcg": ndcg}


def _faithfulness_score(query: str, user_id: str, hits: list[dict]) -> float:
    # Try optional RAGAS / DeepEval when installed & online, otherwise use evaluate_retrieval()
    res = evaluate_retrieval(query, user_id)
    val = res.get("faithfulness", 0.0)
    return float(val) if isinstance(val, (int, float)) else 0.0


def run_ablation(config_name: str, gold: list[dict], user_id: str, k: int = 5) -> dict:
    recalls, mrrs, ndcgs, faiths = [], [], [], []
    for item in gold:
        q = item["query"]
        if config_name == "sparse_only":
            hits = _sparse_search(q, user_id, limit=k)
        elif config_name == "hybrid_rrf_rerank":
            hits = search(q, user_id, limit=k, use_reranker=True)
        else:
            hits = search(q, user_id, limit=k, use_reranker=False)
        m = compute_retrieval_metrics(hits, item, k=k)
        recalls.append(m["recall"])
        mrrs.append(m["mrr"])
        ndcgs.append(m["ndcg"])
        faiths.append(_faithfulness_score(q, user_id, hits))

    n = len(gold) or 1
    return {
        "config": config_name,
        "queries": len(gold),
        f"recall@{k}": round(sum(recalls) / n, 4),
        "mrr": round(sum(mrrs) / n, 4),
        f"ndcg@{k}": round(sum(ndcgs) / n, 4),
        "faithfulness": round(sum(faiths) / n, 4),
    }


def render_markdown(results: list[dict], k: int = 5) -> str:
    lines = [
        "# RAGFlow Evaluation & Ablation Results",
        "",
        f"| Config | Queries | Recall@{k} | MRR | nDCG@{k} | Faithfulness |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| `{r['config']}` | {r['queries']} | {r[f'recall@{k}']:.4f} | "
            f"{r['mrr']:.4f} | {r[f'ndcg@{k}']:.4f} | {r['faithfulness']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def update_readme_eval_table(readme_path: Path, results_md: str) -> bool:
    """Auto-fill the evaluation table in README.md between EVAL_TABLE markers."""
    if not readme_path.is_file():
        return False
    content = readme_path.read_text(encoding="utf-8")
    start_marker = "<!-- EVAL_TABLE_START -->"
    end_marker = "<!-- EVAL_TABLE_END -->"
    if start_marker not in content or end_marker not in content:
        return False
    table_lines = [line for line in results_md.splitlines() if line.startswith("|")]
    block = f"{start_marker}\n" + "\n".join(table_lines) + f"\n{end_marker}"
    before = content.split(start_marker, 1)[0]
    after = content.split(end_marker, 1)[1]
    readme_path.write_text(before + block + after, encoding="utf-8")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RAGFlow retrieval & faithfulness evaluation.")
    parser.add_argument("--gold", default=str(ROOT / "eval" / "gold.jsonl"))
    parser.add_argument("--out-json", default=str(ROOT / "eval" / "baseline.json"))
    parser.add_argument("--out-md", default=str(ROOT / "eval" / "results.md"))
    parser.add_argument("--readme", default=str(ROOT / "README.md"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["sparse_only", "hybrid_rrf", "hybrid_rrf_rerank"],
        help="Ablation configs to run",
    )
    parser.add_argument("--no-write", action="store_true", help="Print results without writing files")
    parser.add_argument("--update-readme", action="store_true", help="Auto-fill README.md from eval results")
    args = parser.parse_args()

    gold = load_gold(Path(args.gold))
    user_id = "eval-baseline-user"
    seed_eval_corpus(user_id)

    results = [run_ablation(cfg, gold, user_id, k=args.k) for cfg in args.configs]
    md = render_markdown(results, k=args.k)
    if not args.no_write:
        Path(args.out_json).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        Path(args.out_md).write_text(md, encoding="utf-8")
        if args.update_readme:
            update_readme_eval_table(Path(args.readme), md)
    print(json.dumps(results, indent=2))
    print("\n---MARKDOWN---\n" + md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
