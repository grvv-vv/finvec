"""
Comprehensive Test Suite for Financial & SEC 10-K Hybrid RAG Analyst.
Validates chunking, BM25 + Dense RRF hybrid search, section filtering,
deterministic citation verification, and FastAPI endpoints.
"""

from __future__ import annotations

from pathlib import Path

import pytest

import config
from api.main import QueryRequest, app, health_check, list_sections, query_filings
from src.document_loader import FinancialDocumentLoader
from src.rag_engine import FinancialRAGEngine, verify_citations
from src.vector_store import FinancialVectorStore


@pytest.fixture
def sample_file_path() -> Path:
    path = config.SAMPLE_FILING_PATH
    assert path.exists(), f"Sample filing missing at: {path}"
    return path


@pytest.fixture
def rag_engine(sample_file_path: Path) -> FinancialRAGEngine:
    store = FinancialVectorStore(use_chroma=False)
    engine = FinancialRAGEngine(vector_store=store)
    index_res = engine.index_document(str(sample_file_path))
    assert index_res["chunks_created"] > 0
    return engine


def test_document_loader_chunking(sample_file_path: Path):
    loader = FinancialDocumentLoader(chunk_size=500, chunk_overlap=100)
    chunks = loader.load_and_chunk_file(sample_file_path)

    assert len(chunks) >= 5
    assert chunks[0].source == sample_file_path.name
    assert chunks[0].page_number >= 1
    sections = {c.section for c in chunks}
    assert any("RISK" in s.upper() for s in sections)
    assert any("MD&A" in s.upper() for s in sections)


def test_hybrid_bm25_and_dense_retrieval_modes(sample_file_path: Path):
    loader = FinancialDocumentLoader()
    chunks = loader.load_and_chunk_file(sample_file_path)

    store = FinancialVectorStore(use_chroma=False)
    assert store.add_chunks(chunks) == len(chunks)

    for mode in ("hybrid", "bm25", "dense"):
        hits = store.similarity_search("semiconductor foundry supply chain 26 weeks", top_k=3, mode=mode)
        assert 1 <= len(hits) <= 3
        assert hits[0]["score"] > 0.0
        assert "page_number" in hits[0]
        assert "section" in hits[0]


def test_section_metadata_filtering_restricts_results(rag_engine: FinancialRAGEngine):
    response = rag_engine.answer_query(
        "What regulatory and supply chain risks are disclosed?",
        top_k=3,
        section_filter="Risk Factors",
        use_llm=False,
    )
    assert len(response["citations"]) >= 1
    assert all("risk factors" in c["section"].lower() for c in response["citations"])


def test_rag_revenue_financial_query(rag_engine: FinancialRAGEngine):
    response = rag_engine.answer_query(
        "What was total consolidated revenue and operating income?",
        use_llm=False,
    )
    assert response["chunks_evaluated"] > 0
    assert len(response["citations"]) > 0
    citation_texts = " ".join(c["snippet"] for c in response["citations"])
    assert "24.85" in citation_texts or "24,850" in citation_texts or "revenue" in citation_texts.lower()
    assert response["citation_audit"]["is_grounded"] is True
    assert response["citation_audit"]["citation_validity_pct"] == 100.0
    assert response["retrieval_time_ms"] < 1000


def test_rag_risk_factors_query(rag_engine: FinancialRAGEngine):
    response = rag_engine.answer_query(
        "What are the foundry concentration and supply chain risks?",
        use_llm=False,
    )
    assert len(response["citations"]) >= 1
    top = response["citations"][0]
    assert "RISK" in top["section"].upper() or "foundry" in top["snippet"].lower()


def test_rag_empty_or_nonsense_query(rag_engine: FinancialRAGEngine):
    response = rag_engine.answer_query("xyzqwerty123456nonexistentword", use_llm=False)
    assert "No relevant financial disclosures found" in response["answer"]
    assert response["citations"] == []


def test_citation_verifier_flags_hallucinated_source_ids():
    valid = verify_citations("Revenue reached $24.85B [1] with 42.6% gross margin [2].", num_sources=3)
    assert valid["is_grounded"] is True
    assert valid["citation_validity_pct"] == 100.0
    assert valid["invalid_citations"] == []

    hallucinated = verify_citations("Revenue reached $24.85B [1] per footnote [9].", num_sources=3)
    assert hallucinated["is_grounded"] is False
    assert hallucinated["invalid_citations"] == [9]
    assert hallucinated["citation_validity_pct"] == 50.0


def test_fastapi_contract_and_endpoints():
    schema = app.openapi()
    assert "/health" in schema["paths"]
    assert "/sections" in schema["paths"]
    assert "/query" in schema["paths"]

    health = health_check()
    assert health["status"] == "ok"
    assert health["chunks_indexed"] > 0

    sections = list_sections()["sections"]
    assert len(sections) >= 3

    resp = query_filings(
        QueryRequest(
            query="What is the EU AI Act penalty?",
            top_k=3,
            retrieval_mode="hybrid",
            use_llm=False,
        )
    )
    assert resp["citation_audit"]["is_grounded"] is True
    assert "7%" in resp["answer"] or any("7%" in c["snippet"] for c in resp["citations"])
