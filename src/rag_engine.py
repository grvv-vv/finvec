"""
RAG Engine & Synthesis Module
Orchestrates hybrid retrieval (BM25 + Dense RRF), unanswerable-query abstention gating,
grounded synthesis via Google GenAI (gemini-3.5-flash-lite) or extractive fallback,
and deterministic citation verification.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any

import config
from src.document_loader import FinancialDocumentLoader
from src.vector_store import STOPWORDS, FinancialVectorStore, RetrievalMode

logger = logging.getLogger(__name__)

# Critical corporate/financial anchor nouns: if a user explicitly asks for one of these
# and it appears nowhere in the indexed filings, abstain rather than hallucinating.
CRITICAL_FACT_ANCHORS = frozenset(
    {
        "ceo", "cfo", "cto", "chairman", "founder", "officer",
        "dividend", "dividends", "buyback", "repurchase",
        "headquarters", "street", "address", "employees", "headcount",
        "lawsuit", "litigation", "debt", "bond", "bonds", "merger",
    }
)


def verify_citations(answer: str, num_sources: int) -> dict[str, Any]:
    """
    Deterministically audit every [N] citation marker in a synthesized answer
    against the retrieved source count to catch hallucinated or missing citations.
    """
    raw_refs = [int(match) for match in re.findall(r"\[(\d+)\]", answer)]
    unique_refs = sorted(set(raw_refs))
    valid_refs = [ref for ref in unique_refs if 1 <= ref <= num_sources]
    invalid_refs = [ref for ref in unique_refs if ref < 1 or ref > num_sources]

    if not unique_refs:
        validity_pct = 0.0 if num_sources > 0 else 100.0
    else:
        validity_pct = round(100.0 * len(valid_refs) / len(unique_refs), 1)

    is_grounded = len(valid_refs) > 0 and len(invalid_refs) == 0
    return {
        "cited_sources": valid_refs,
        "invalid_citations": invalid_refs,
        "citation_validity_pct": validity_pct,
        "is_grounded": is_grounded,
    }


class FinancialRAGEngine:
    """
    End-to-end Hybrid RAG orchestrator for SEC financial filings.
    Guarantees verifiable source citations, unanswerable-query abstention,
    section & multi-filing filtering, and citation auditing.
    """

    def __init__(self, vector_store: FinancialVectorStore | None = None):
        self.loader = FinancialDocumentLoader()
        self.vector_store = vector_store or FinancialVectorStore()
        self.indexed_files: set[str] = set()

    def index_document(self, file_path: str) -> dict[str, Any]:
        """Load, parse, and index a financial filing into the hybrid vector store."""
        start_time = time.perf_counter()
        chunks = self.loader.load_and_chunk_file(file_path)
        count = self.vector_store.add_chunks(chunks)
        self.indexed_files.add(os.path.basename(file_path))
        elapsed_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "file": os.path.basename(file_path),
            "chunks_created": count,
            "sections_detected": self.vector_store.available_sections(),
            "indexing_time_ms": elapsed_ms,
        }

    def _should_abstain(self, query: str, hits: list[dict[str, Any]]) -> tuple[bool, str | None]:
        """
        Determine whether retrieved evidence is insufficient to answer the query faithfully.
        Prevents false-grounding hallucinations when a filing does not disclose the requested fact.
        """
        if not hits:
            return True, "No relevant chunks retrieved."

        coverage = self.vector_store.query_term_coverage(query)
        missing_lower = {term.lower() for term in coverage["missing_terms"]}

        # 1. Missing explicit corporate/financial anchor fact (e.g., CEO, dividend, buyback, address)
        missing_anchors = sorted(missing_lower & CRITICAL_FACT_ANCHORS)
        if missing_anchors:
            return (
                True,
                f"Requested disclosure term(s) {missing_anchors} do not appear anywhere in the indexed filings.",
            )

        # 2. Extremely low raw relevance across both BM25 and cosine similarity
        top = hits[0]
        raw_bm25 = float(top.get("raw_bm25", 0.0))
        raw_cosine = float(top.get("raw_cosine", 0.0))
        if raw_bm25 < 0.8 and raw_cosine < 0.08:
            return (
                True,
                f"Top retrieval confidence too low (raw_bm25={raw_bm25:.2f}, raw_cosine={raw_cosine:.2f}).",
            )

        return False, None

    def answer_query(
        self,
        query: str,
        top_k: int = config.DEFAULT_TOP_K,
        retrieval_mode: RetrievalMode = config.DEFAULT_RETRIEVAL_MODE,
        section_filter: str | None = None,
        source_filter: str | None = None,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """
        Execute hybrid retrieval, run deterministic abstention gating, synthesize a grounded
        answer, and verify citations with latency telemetry.
        """
        start_time = time.perf_counter()

        retrieved_hits = self.vector_store.similarity_search(
            query,
            top_k=top_k,
            mode=retrieval_mode,
            section_filter=section_filter,
            source_filter=source_filter,
        )
        retrieval_ms = round((time.perf_counter() - start_time) * 1000, 2)

        abstain, reason = self._should_abstain(query, retrieved_hits)
        if abstain:
            msg = (
                "No relevant financial disclosures found: this information is not disclosed "
                "in the indexed SEC filings."
            )
            return {
                "query": query,
                "answer": msg,
                "abstained": True,
                "abstention_reason": reason,
                "citations": [],
                "citation_audit": verify_citations("", 0),
                "retrieval_mode": retrieval_mode,
                "vector_backend": self.vector_store.vector_backend,
                "synthesis_backend": "abstention-gate",
                "retrieval_time_ms": retrieval_ms,
                "total_time_ms": retrieval_ms,
                "chunks_evaluated": 0,
            }

        citations = [
            {
                "citation_id": f"[{idx + 1}]",
                "chunk_id": hit.get("chunk_id", f"chunk_{idx + 1}"),
                "source": hit["source"],
                "page": hit["page_number"],
                "section": hit["section"],
                "similarity_score": hit["score"],
                "retriever": hit.get("retriever", retrieval_mode),
                "snippet": hit["text"][:260] + "..." if len(hit["text"]) > 260 else hit["text"],
            }
            for idx, hit in enumerate(retrieved_hits)
        ]

        answer, backend_used = self._synthesize_answer(query, retrieved_hits, use_llm=use_llm)
        citation_audit = verify_citations(answer, len(citations))
        total_ms = round((time.perf_counter() - start_time) * 1000, 2)

        return {
            "query": query,
            "answer": answer,
            "abstained": False,
            "abstention_reason": None,
            "citations": citations,
            "citation_audit": citation_audit,
            "retrieval_mode": retrieval_mode,
            "vector_backend": self.vector_store.vector_backend,
            "synthesis_backend": backend_used,
            "retrieval_time_ms": retrieval_ms,
            "total_time_ms": total_ms,
            "chunks_evaluated": len(retrieved_hits),
        }

    def _synthesize_answer(
        self,
        query: str,
        hits: list[dict[str, Any]],
        use_llm: bool = True,
    ) -> tuple[str, str]:
        """Use modern `google-genai` SDK (gemini-3.5-flash-lite) when configured, else extractive fallback."""
        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        if use_llm and gemini_key and gemini_key != "your_gemini_api_key_here":
            try:
                from google import genai

                model_name = os.getenv("GEMINI_MODEL", config.DEFAULT_GEMINI_MODEL).strip()
                client = genai.Client(api_key=gemini_key)
                prompt = self._build_prompt(query, hits)
                response = client.models.generate_content(model=model_name, contents=prompt)
                text = (response.text or "").strip()
                if text:
                    return text, f"gemini ({model_name})"
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                logger.warning("Gemini synthesis unavailable, falling back to extractive mode: %s", exc)

        return self._extractive_synthesis(query, hits), "extractive-grounded"

    def _build_prompt(self, query: str, hits: list[dict[str, Any]]) -> str:
        """Construct an audited prompt with strict ground-truth citation constraints."""
        context_blocks = [
            (
                f"Source [{idx + 1}] (Filing: {hit['source']}, Page: {hit['page_number']}, "
                f"Section: {hit['section']}):\n{hit['text']}"
            )
            for idx, hit in enumerate(hits)
        ]
        context_str = "\n\n".join(context_blocks)

        return (
            "You are a senior Financial & SEC 10-K Analyst.\n"
            "Answer the question strictly and concisely using ONLY the provided financial context.\n"
            "Cite every factual claim inline using [1], [2], etc., matching the source indices below.\n"
            "Preserve exact numbers, dollar amounts, percentages, and fiscal years.\n"
            "If the context does not disclose the answer, state explicitly that it is not disclosed.\n\n"
            f"CONTEXT DISCLOSURES:\n{context_str}\n\n"
            f"QUESTION: {query}\n\n"
            "GROUNDED FINANCIAL ANALYSIS:"
        )

    def _extractive_synthesis(self, query: str, hits: list[dict[str, Any]]) -> str:
        """Extract the highest-signal sentences from top retrieved chunks with inline citations."""
        query_terms = [
            w for w in re.findall(r"\b[a-z0-9]{2,}\b", query.lower()) if w not in STOPWORDS
        ]
        query_stems = {w[:5] if len(w) >= 6 else w for w in query_terms}

        scored_sentences: list[tuple[float, str]] = []
        seen: set[str] = set()

        for idx, hit in enumerate(hits):
            rank_weight = max(0.5, 1.5 - 0.35 * idx)
            sentences = [
                " ".join(s.split()).strip()
                for s in re.split(r"(?<=[.!?])\s+|\n+", hit["text"])
                if len(" ".join(s.split()).strip()) >= 25
            ]
            for s_idx, clean in enumerate(sentences):
                if clean in seen:
                    continue
                s_terms = [
                    w for w in re.findall(r"\b[a-z0-9]{2,}\b", clean.lower()) if w not in STOPWORDS
                ]
                s_stems = {w[:5] if len(w) >= 6 else w for w in s_terms}
                overlap = len(query_stems & s_stems)
                if overlap >= 1:
                    seen.add(clean)
                    num_bonus = 0.4 if re.search(r"[\$%]|\d", clean) else 0.0
                    score = (overlap + num_bonus) * rank_weight
                    scored_sentences.append((score, f"- {clean} [{idx + 1}]"))
                    if idx == 0 and s_idx + 1 < len(sentences):
                        nxt = sentences[s_idx + 1]
                        if nxt not in seen and re.search(r"[\$%]|\d", nxt):
                            seen.add(nxt)
                            scored_sentences.append((score - 0.1, f"- {nxt} [{idx + 1}]"))

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        top_lines = [line for _, line in scored_sentences[:4]]

        if not top_lines:
            snippet = " ".join(hits[0]["text"][:280].split()).strip()
            return (
                f"According to disclosures in {hits[0]['section']} (Page {hits[0]['page_number']}):\n\n"
                f'"{snippet}..." [1]'
            )

        body = "\n".join(top_lines)
        return (
            f"Based on audited SEC 10-K disclosures in {hits[0]['section']}:\n\n"
            f"{body}\n\n"
            f"Verified from {hits[0]['source']} (Page {hits[0]['page_number']})."
        )
