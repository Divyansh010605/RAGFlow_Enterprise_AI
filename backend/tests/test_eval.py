import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_eval import compute_retrieval_metrics, load_gold, render_markdown, run_ablation, seed_eval_corpus


def test_gold_dataset_has_10_questions():
    gold = load_gold(ROOT / "eval" / "gold.jsonl")
    assert len(gold) == 10
    for item in gold:
        assert item["id"]
        assert item["query"]
        assert item["expected_doc"]


def test_eval_metrics_and_ablation():
    gold = load_gold(ROOT / "eval" / "gold.jsonl")
    seed_eval_corpus("eval-test-user")

    res_sparse = run_ablation("sparse_only", gold, "eval-test-user", k=5)
    res_hybrid = run_ablation("hybrid_rrf", gold, "eval-test-user", k=5)

    assert 0.0 <= res_sparse["recall@5"] <= 1.0
    assert 0.0 <= res_hybrid["recall@5"] <= 1.0
    assert res_hybrid["recall@5"] >= 0.8
    assert res_hybrid["mrr"] > 0.0
    assert res_hybrid["ndcg@5"] > 0.0
    assert 0.0 <= res_hybrid["faithfulness"] <= 1.0

    md = render_markdown([res_sparse, res_hybrid], k=5)
    assert "sparse_only" in md
    assert "hybrid_rrf" in md
