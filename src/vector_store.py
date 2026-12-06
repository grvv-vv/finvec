"""
Hybrid Vector Store & Retrieval Engine
Combines persistent ChromaDB dense embeddings (or TF-IDF cosine fallback) with Okapi BM25
lexical search via Reciprocal Rank Fusion (RRF), plus optional SEC section filtering.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any, Literal

import config
from src.document_loader import FinancialDocumentChunk

logger = logging.getLogger(__name__)
RetrievalMode = Literal["hybrid", "dense", "bm25"]

STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "what", "which", "where", "when", "who", "how", "did",
        "does", "our", "their", "its", "into", "under", "over", "any", "all", "not",
        "may", "can", "will", "about", "during", "compared", "much", "many", "such",
    }
)


class FinancialVectorStore:
    """
    Hybrid retrieval engine for SEC financial filings.
    Supports:
      - Dense vector search via ChromaDB + SentenceTransformers (with TF-IDF cosine fallback)
      - Lexical Okapi BM25 scoring (high precision on financial figures, tickers, and SEC terms)
      - Reciprocal Rank Fusion (RRF) combining both rankings
      - Metadata filtering by SEC section (e.g., ITEM 1A, ITEM 7, ITEM 8)
    """

    def __init__(self, persist_dir: str = str(config.CHROMA_DIR), use_chroma: bool = True):
        self.persist_dir = persist_dir
        self.chunks: list[FinancialDocumentChunk] = []
        self._chunk_by_id: dict[str, FinancialDocumentChunk] = {}
        self._chunk_tokens: dict[str, list[str]] = {}
        self._doc_freq: dict[str, int] = {}
        self._avg_doc_len: float = 0.0
        self._chroma_collection = None
        self._use_chroma = False

        if use_chroma:
            self._init_backend()

    def _init_backend(self) -> None:
        """Initialize persistent ChromaDB + SentenceTransformers; fall back gracefully if unavailable."""
        try:
            import chromadb
            from chromadb.utils import embedding_functions

            client = chromadb.PersistentClient(path=self.persist_dir)
            embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
                model_name=config.EMBEDDING_MODEL_NAME
            )
            self._chroma_collection = client.get_or_create_collection(
                name=config.CHROMA_COLLECTION_NAME,
                embedding_function=embedding_fn,
                metadata={"hnsw:space": "cosine"},
            )
            self._use_chroma = True
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            logger.debug("ChromaDB unavailable, using lightweight in-memory hybrid backend: %s", exc)
            self._use_chroma = False

    def add_chunks(self, chunks: list[FinancialDocumentChunk]) -> int:
        """Index document chunks into both BM25 lexical index and dense vector store."""
        for chunk in chunks:
            if chunk.chunk_id in self._chunk_by_id:
                continue
            self.chunks.append(chunk)
            self._chunk_by_id[chunk.chunk_id] = chunk
            tokens = self._tokenize(chunk.text)
            self._chunk_tokens[chunk.chunk_id] = tokens

        self._rebuild_bm25_stats()

        if self._use_chroma and self._chroma_collection is not None and chunks:
            self._chroma_collection.upsert(
                ids=[c.chunk_id for c in chunks],
                documents=[c.text for c in chunks],
                metadatas=[
                    {
                        "source": c.source,
                        "page_number": c.page_number,
                        "section": c.section,
                    }
                    for c in chunks
                ],
            )

        return len(chunks)

    def available_sections(self) -> list[str]:
        """Return sorted unique SEC sections present in the index."""
        return sorted({c.section for c in self.chunks})

    def _rebuild_bm25_stats(self) -> None:
        """Recompute corpus document frequencies and average chunk length for Okapi BM25."""
        self._doc_freq.clear()
        total_len = 0
        for chunk in self.chunks:
            tokens = self._chunk_tokens.get(chunk.chunk_id, [])
            total_len += len(tokens)
            for term in set(tokens):
                self._doc_freq[term] = self._doc_freq.get(term, 0) + 1
        self._avg_doc_len = (total_len / len(self.chunks)) if self.chunks else 0.0

    def similarity_search(
        self,
        query: str,
        top_k: int = config.DEFAULT_TOP_K,
        mode: RetrievalMode = config.DEFAULT_RETRIEVAL_MODE,
        section_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve top_k relevant chunks using hybrid RRF (default), BM25-only, or dense-only search.
        Optionally filters results to a specific SEC filing section.
        """
        if not self.chunks or not query.strip():
            return []

        candidate_k = min(len(self.chunks), max(top_k * 3, 10))

        if mode == "bm25":
            return self._bm25_search(query, top_k=top_k, section_filter=section_filter)

        if mode == "dense":
            return self._dense_search(query, top_k=top_k, section_filter=section_filter)

        # Hybrid mode: Reciprocal Rank Fusion (RRF) of dense/vector + BM25 rankings
        dense_hits = self._dense_search(query, top_k=candidate_k, section_filter=section_filter)
        bm25_hits = self._bm25_search(query, top_k=candidate_k, section_filter=section_filter)

        if not dense_hits and not bm25_hits:
            return []

        return self._reciprocal_rank_fusion(dense_hits, bm25_hits, top_k=top_k)

    def _matches_section(self, section: str, section_filter: str | None) -> bool:
        if not section_filter or section_filter.lower() == "all":
            return True
        return section_filter.lower() in section.lower()

    def _dense_search(
        self,
        query: str,
        top_k: int,
        section_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Dense vector search via ChromaDB or normalized TF-IDF cosine fallback."""
        if self._use_chroma and self._chroma_collection is not None:
            where = None
            if section_filter and section_filter.lower() != "all":
                matching = [s for s in self.available_sections() if section_filter.lower() in s.lower()]
                if not matching:
                    return []
                where = {"section": matching[0]} if len(matching) == 1 else {"section": {"$in": matching}}

            results = self._chroma_collection.query(
                query_texts=[query],
                n_results=min(top_k, len(self.chunks)),
                where=where,
            )
            hits: list[dict[str, Any]] = []
            if results and results.get("documents") and results["documents"][0]:
                ids = results["ids"][0]
                docs = results["documents"][0]
                metas = results["metadatas"][0]
                dists = results["distances"][0] if results.get("distances") else [0.5] * len(docs)
                for chunk_id, doc_text, meta, distance in zip(ids, docs, metas, dists, strict=False):
                    score = round(max(0.0, 1.0 - float(distance)), 4)
                    hits.append(
                        {
                            "chunk_id": chunk_id,
                            "text": doc_text,
                            "score": score,
                            "source": meta["source"],
                            "page_number": meta["page_number"],
                            "section": meta["section"],
                            "retriever": "chroma-dense",
                        }
                    )
                return hits

        return self._tfidf_cosine_search(query, top_k=top_k, section_filter=section_filter)

    def _tfidf_cosine_search(
        self,
        query: str,
        top_k: int,
        section_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Zero-dependency TF-IDF cosine similarity fallback."""
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        n_docs = len(self.chunks)
        q_vec = self._tfidf_vector(query_tokens, n_docs)

        scored: list[tuple[float, FinancialDocumentChunk]] = []
        for chunk in self.chunks:
            if not self._matches_section(chunk.section, section_filter):
                continue
            d_vec = self._tfidf_vector(self._chunk_tokens.get(chunk.chunk_id, []), n_docs)
            score = self._cosine_similarity(q_vec, d_vec)
            if score > 0.0:
                scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "score": round(score, 4),
                "source": chunk.source,
                "page_number": chunk.page_number,
                "section": chunk.section,
                "retriever": "tfidf-cosine",
            }
            for score, chunk in scored[:top_k]
        ]

    def _bm25_search(
        self,
        query: str,
        top_k: int,
        section_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Okapi BM25 lexical scoring with exact financial token preservation."""
        query_tokens = self._tokenize(query)
        if not query_tokens or not self.chunks:
            return []

        n_docs = len(self.chunks)
        avg_len = self._avg_doc_len or 1.0
        k1 = config.BM25_K1
        b = config.BM25_B

        scored: list[tuple[float, FinancialDocumentChunk]] = []
        for chunk in self.chunks:
            if not self._matches_section(chunk.section, section_filter):
                continue
            doc_tokens = self._chunk_tokens.get(chunk.chunk_id, [])
            if not doc_tokens:
                continue

            tf_map: dict[str, int] = {}
            for tok in doc_tokens:
                tf_map[tok] = tf_map.get(tok, 0) + 1

            doc_len = len(doc_tokens)
            bm25_score = 0.0
            for q_tok in set(query_tokens):
                tf = tf_map.get(q_tok, 0)
                if tf == 0:
                    continue
                df = self._doc_freq.get(q_tok, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + k1 * (1.0 - b + b * (doc_len / avg_len))
                bm25_score += idf * ((tf * (k1 + 1.0)) / denom)

            if bm25_score > 0.0:
                scored.append((bm25_score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        max_raw = scored[0][0] if scored else 1.0

        return [
            {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "score": round(score / max_raw, 4) if max_raw > 0 else 0.0,
                "raw_bm25": round(score, 4),
                "source": chunk.source,
                "page_number": chunk.page_number,
                "section": chunk.section,
                "retriever": "bm25",
            }
            for score, chunk in scored[:top_k]
        ]

    def _reciprocal_rank_fusion(
        self,
        dense_hits: list[dict[str, Any]],
        bm25_hits: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        """Fuse dense and BM25 ranked lists via Reciprocal Rank Fusion (RRF)."""
        rrf_k = config.RRF_K
        rrf_scores: dict[str, float] = {}
        hit_payload: dict[str, dict[str, Any]] = {}

        for rank, hit in enumerate(dense_hits, start=1):
            cid = hit["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            hit_payload[cid] = hit

        for rank, hit in enumerate(bm25_hits, start=1):
            cid = hit["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            if cid not in hit_payload:
                hit_payload[cid] = hit

        ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]
        max_rrf = rrf_scores[ranked_ids[0]] if ranked_ids else 1.0

        fused: list[dict[str, Any]] = []
        for cid in ranked_ids:
            base = dict(hit_payload[cid])
            base["rrf_score"] = round(rrf_scores[cid], 6)
            base["score"] = round(rrf_scores[cid] / max_rrf, 4) if max_rrf > 0 else 0.0
            base["retriever"] = "hybrid-rrf"
            fused.append(base)
        return fused

    def _tokenize(self, text: str) -> list[str]:
        """Financial-aware tokenizer preserving numbers, currency, percentages, and filtering stopwords."""
        raw = re.findall(r"\b[a-z0-9][a-z0-9_\$%\.\-]*\b", text.lower())
        return [tok for tok in raw if len(tok) > 1 and tok not in STOPWORDS]

    def _tfidf_vector(self, tokens: list[str], n_docs: int) -> dict[str, float]:
        tf: dict[str, int] = {}
        for tok in tokens:
            tf[tok] = tf.get(tok, 0) + 1
        vec: dict[str, float] = {}
        for tok, count in tf.items():
            df = self._doc_freq.get(tok, 0)
            idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
            vec[tok] = (1.0 + math.log(count)) * idf
        return vec

    def _cosine_similarity(self, vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
        if not vec_a or not vec_b:
            return 0.0
        common = set(vec_a.keys()) & set(vec_b.keys())
        if not common:
            return 0.0
        dot = sum(vec_a[k] * vec_b[k] for k in common)
        norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
        norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
        return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0
