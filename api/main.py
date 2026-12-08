"""FastAPI service exposing Hybrid RAG query, filing upload/indexing, section discovery, and health endpoints."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

import config
from src.rag_engine import FinancialRAGEngine

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB safety cap
ALLOWED_EXTENSIONS = {".pdf", ".txt"}

app = FastAPI(
    title="Financial & SEC 10-K Hybrid RAG API",
    version="1.1.0",
    description="Hybrid retrieval (Okapi BM25 + Dense Vector RRF), multi-filing upload, and deterministic abstention + citation auditing.",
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
    source_filter: str | None = Field(default=None, description="Optional filing filename filter for multi-document isolation")
    use_llm: bool = Field(default=True, description="Use Gemini 3.5 synthesis when GEMINI_API_KEY is configured")


@app.get("/health")
def health_check() -> dict[str, object]:
    engine = get_engine()
    return {
        "status": "ok",
        "service": "financial-rag-analyst-api",
        "vector_backend": engine.vector_store.vector_backend,
        "indexed_files": sorted(engine.indexed_files),
        "chunks_indexed": len(engine.vector_store.chunks),
    }


@app.get("/files")
def list_indexed_files() -> dict[str, list[str]]:
    engine = get_engine()
    return {"files": engine.vector_store.available_sources()}


@app.get("/sections")
def list_sections() -> dict[str, list[str]]:
    engine = get_engine()
    return {"sections": engine.vector_store.available_sections()}


@app.post("/upload")
async def upload_and_index_filing(file: Annotated[UploadFile, File(...)]) -> dict[str, object]:
    """Upload a custom SEC PDF or TXT filing and index it into the hybrid store."""
    filename = Path(file.filename or "filing.txt").name
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{suffix}'. Upload .pdf or .txt.")

    raw = await file.read()
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=400, detail="File must be non-empty and <= 10 MB.")

    with tempfile.TemporaryDirectory() as tmpdir:
        target = Path(tmpdir) / filename
        target.write_bytes(raw)
        result = get_engine().index_document(str(target))
    return result


@app.post("/query")
def query_filings(payload: QueryRequest) -> dict[str, object]:
    engine = get_engine()
    return engine.answer_query(
        query=payload.query,
        top_k=payload.top_k,
        retrieval_mode=payload.retrieval_mode,
        section_filter=payload.section_filter,
        source_filter=payload.source_filter,
        use_llm=payload.use_llm,
    )
