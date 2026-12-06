"""Automated retrieval & citation evaluation suite comparing BM25, Dense, and Hybrid RRF."""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config
from src.rag_engine import FinancialRAGEngine
from src.vector_store import FinancialVectorStore, RetrievalMode

EVAL_DIR = Path(__file__).resolve().parent
QUERIES_PATH = EVAL_DIR / "benchmark_queries.json"
RESULTS_JSON = EVAL_DIR / "results.json"
RESULTS_MD = EVAL_DIR / "results.md"


def evaluate_mode(engine: FinancialRAGEngine, queries: list[dict], mode: RetrievalMode) -> dict:
    recall_at_3 = 0
    recall_at_5 = 0
    section_p1 = 0
    mrr_scores: list[float] = []
    citation_valid_count = 0
    latencies_ms: list[float] = []

    for item in queries:
        res = engine.answer_query(
            item["query"],
            top_k=5,
            retrieval_mode=mode,
            use_llm=False,
        )
        latencies_ms.append(res["retrieval_time_ms"])
        citations = res["citations"]
        fact = item["expected_fact"].lower()
        sec = item["expected_section"].lower()

        if citations and sec in citations[0]["section"].lower():
            section_p1 += 1

        rank_found = None
        for idx, cit in enumerate(citations, start=1):
            # Look up full chunk text via chunk_id for exact recall check
            chunk = engine.vector_store._chunk_by_id.get(cit["chunk_id"])
            haystack = (chunk.text if chunk else cit["snippet"]).lower()
            if fact in haystack:
                rank_found = idx
                break

        if rank_found is not None:
            mrr_scores.append(1.0 / rank_found)
            if rank_found <= 3:
                recall_at_3 += 1
            if rank_found <= 5:
                recall_at_5 += 1
        else:
            mrr_scores.append(0.0)

        if res["citation_audit"]["is_grounded"] and res["citation_audit"]["citation_validity_pct"] == 100.0:
            citation_valid_count += 1

    n = len(queries)
    sorted_lat = sorted(latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))

    return {
        "mode": mode,
        "queries": n,
        "recall_at_3_pct": round(100.0 * recall_at_3 / n, 1),
        "recall_at_5_pct": round(100.0 * recall_at_5 / n, 1),
        "section_precision_at_1_pct": round(100.0 * section_p1 / n, 1),
        "mrr": round(statistics.mean(mrr_scores), 3),
        "citation_validity_pct": round(100.0 * citation_valid_count / n, 1),
        "p50_retrieval_ms": round(statistics.median(latencies_ms), 2),
        "p95_retrieval_ms": round(sorted_lat[p95_idx], 2),
    }


def main() -> None:
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    store = FinancialVectorStore(use_chroma=False)
    engine = FinancialRAGEngine(vector_store=store)
    engine.index_document(str(config.SAMPLE_FILING_PATH))

    modes: list[RetrievalMode] = ["bm25", "dense", "hybrid"]
    summary = {mode: evaluate_mode(engine, queries, mode) for mode in modes}

    RESULTS_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# SEC 10-K Retrieval & Grounding Benchmark (12 Grounded Analyst Queries)",
        "",
        "| Retrieval Mode | Fact Recall@3 | Fact Recall@5 | Section Precision@1 | MRR | Citation Validity | p50 Latency | p95 Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mode in modes:
        r = summary[mode]
        lines.append(
            f"| **{mode.upper()}** | {r['recall_at_3_pct']}% | {r['recall_at_5_pct']}% | "
            f"{r['section_precision_at_1_pct']}% | {r['mrr']:.3f} | {r['citation_validity_pct']}% | "
            f"{r['p50_retrieval_ms']} ms | {r['p95_retrieval_ms']} ms |"
        )
    lines.append("")
    RESULTS_MD.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
