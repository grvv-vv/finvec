"""FastAPI service exposing Hybrid RAG query, section discovery, and health endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

import config
from src.rag_engine import FinancialRAGEngine

app = FastAPI(
    title="Financial & SEC 10-K Hybrid RAG API",
    version="1.0.0",
    description="Hybrid retrieval (Okapi BM25 + Dense Vector RRF) with deterministic citation verification.",
)

_engine: FinancialRAGEngine | None = None


def get_engine() -> FinancialRAGEngine:
    """Lazily initialize and index the default SEC 10-K filing."""
    global _engine
    if _engine is None:
        engine = FinancialRAGEngine()
        if config.SAMPLE_FILING_PATH.exists():
            engine.index_document(str(config.SAMPLE_FILING_PATH))
        _engine = engine
    return _engine


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=2, description="Financial question to answer from indexed SEC filings")
    top_k: int = Field(default=config.DEFAULT_TOP_K, ge=1, le=10)
    retrieval_mode: Literal["hybrid", "bm25", "dense"] = Field(default="hybrid")
    section_filter: str | None = Field(default=None, description="Optional SEC section filter, e.g. 'ITEM 1A'")
    use_llm: bool = Field(default=True, description="Use Gemini 3.5 synthesis when GEMINI_API_KEY is configured")


@app.get("/health")
def health_check() -> dict[str, object]:
    engine = get_engine()
    return {
        "status": "ok",
        "service": "financial-rag-analyst-api",
        "indexed_files": sorted(engine.indexed_files),
        "chunks_indexed": len(engine.vector_store.chunks),
    }


@app.get("/sections")
def list_sections() -> dict[str, list[str]]:
    engine = get_engine()
    return {"sections": engine.vector_store.available_sections()}


@app.post("/query")
def query_filings(payload: QueryRequest) -> dict[str, object]:
    engine = get_engine()
    return engine.answer_query(
        query=payload.query,
        top_k=payload.top_k,
        retrieval_mode=payload.retrieval_mode,
        section_filter=payload.section_filter,
        use_llm=payload.use_llm,
    )
