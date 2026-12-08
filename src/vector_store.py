"""
Hybrid Vector Store & Retrieval Engine
Combines persistent ChromaDB dense embeddings or our native C11 vector search engine
(`minivec-c` via ctypes, with pure-Python TF-IDF cosine fallback) with Okapi BM25
lexical search via Reciprocal Rank Fusion (RRF), plus SEC section & multi-filing source
filtering and raw-confidence telemetry for deterministic unanswerable-query abstention.
"""

from __future__ import annotations

import array
import logging
import math
import re
from typing import Any, Literal

import config
from src.c_engine import MiniVecEngine, is_c_engine_available
from src.document_loader import FinancialDocumentChunk

logger = logging.getLogger(__name__)
RetrievalMode = Literal["hybrid", "dense", "bm25"]

STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
        "have", "has", "had", "what", "which", "where", "when", "who", "how", "did",
        "does", "our", "their", "its", "into", "under", "over", "any", "all", "not",
        "may", "can", "will", "about", "during", "compared", "much", "many", "such",
        "per", "year", "fiscal", "corp", "company", "could", "money", "business",
    }
)


def _stem(token: str) -> str:
    """Lightweight financial prefix stemmer (e.g., 'regulators'/'regulatory' -> 'regulat')."""
    if len(token) >= 7 and token.isalpha():
        return token[:6]
    if len(token) >= 5 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


class FinancialVectorStore:
    """
    Hybrid retrieval engine for SEC financial filings.
    Supports:
      - Dense vector search via ChromaDB + SentenceTransformers (with TF-IDF cosine fallback)
      - Lexical Okapi BM25 scoring with raw un-normalized score retention
      - Reciprocal Rank Fusion (RRF) combining both rankings
      - Metadata filtering by SEC section and source filename (multi-filing isolation)
    """

    def __init__(
        self,
        persist_dir: str = str(config.CHROMA_DIR),
        use_chroma: bool = True,
        use_c_engine: bool = True,
        quantize_c_vectors: bool = False,
    ):
        self.persist_dir = persist_dir
        self.chunks: list[FinancialDocumentChunk] = []
        self._chunk_by_id: dict[str, FinancialDocumentChunk] = {}
        self._chunk_tokens: dict[str, list[str]] = {}
        self._chunk_stems: dict[str, set[str]] = {}
        self._doc_freq: dict[str, int] = {}
        self._stem_doc_freq: dict[str, int] = {}
        self._vocab: dict[str, int] = {}
        self._avg_doc_len: float = 0.0
        self._chroma_collection = None
        self._use_chroma = False
        self._use_c_engine = use_c_engine and is_c_engine_available()
        self._quantize_c_vectors = quantize_c_vectors
        self._c_index: MiniVecEngine | None = None

        if use_chroma:
            self._init_backend()

    @property
    def vector_backend(self) -> str:
        """Report the active dense retrieval engine backend."""
        if self._use_chroma:
            return "chroma-dense"
        if self._use_c_engine:
            return "c-native-int8" if self._quantize_c_vectors else "c-native-f32"
        return "python-tfidf"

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
        added = 0
        new_chunks: list[FinancialDocumentChunk] = []
        for chunk in chunks:
            if chunk.chunk_id in self._chunk_by_id:
                continue
            self.chunks.append(chunk)
            self._chunk_by_id[chunk.chunk_id] = chunk
            tokens = self._tokenize(chunk.text)
            self._chunk_tokens[chunk.chunk_id] = tokens
            self._chunk_stems[chunk.chunk_id] = {_stem(t) for t in tokens}
            new_chunks.append(chunk)
            added += 1

        self._rebuild_bm25_stats()

        if self._use_chroma and self._chroma_collection is not None and new_chunks:
            self._chroma_collection.upsert(
                ids=[c.chunk_id for c in new_chunks],
                documents=[c.text for c in new_chunks],
                metadatas=[
                    {
                        "source": c.source,
                        "page_number": c.page_number,
                        "section": c.section,
                    }
                    for c in new_chunks
                ],
            )

        return added

    def available_sections(self) -> list[str]:
        """Return sorted unique SEC sections present in the index."""
        return sorted({c.section for c in self.chunks})

    def available_sources(self) -> list[str]:
        """Return sorted unique filing filenames indexed."""
        return sorted({c.source for c in self.chunks})

    def query_term_coverage(self, query: str) -> dict[str, Any]:
        """Measure how many distinctive query stems actually exist anywhere in the indexed corpus."""
        tokens = [t for t in self._tokenize(query) if not t.isdigit()]
        if not tokens:
            return {"total_terms": 0, "matched_terms": 0, "missing_terms": [], "coverage_ratio": 0.0}

        stems = [_stem(t) for t in tokens]
        missing = [tok for tok, st in zip(tokens, stems, strict=False) if self._stem_doc_freq.get(st, 0) == 0]
        matched = len(tokens) - len(missing)
        return {
            "total_terms": len(tokens),
            "matched_terms": matched,
            "missing_terms": missing,
            "coverage_ratio": round(matched / len(tokens), 3),
        }

    def _rebuild_bm25_stats(self) -> None:
        """Recompute corpus document frequencies, vocabulary, and native C vector index."""
        self._doc_freq.clear()
        self._stem_doc_freq.clear()
        total_len = 0
        for chunk in self.chunks:
            tokens = self._chunk_tokens.get(chunk.chunk_id, [])
            total_len += len(tokens)
            for term in set(tokens):
                self._doc_freq[term] = self._doc_freq.get(term, 0) + 1
            for st in self._chunk_stems.get(chunk.chunk_id, set()):
                self._stem_doc_freq[st] = self._stem_doc_freq.get(st, 0) + 1
        self._avg_doc_len = (total_len / len(self.chunks)) if self.chunks else 0.0
        self._vocab = {term: idx for idx, term in enumerate(sorted(self._doc_freq.keys()))}
        self._rebuild_c_index()

    def _rebuild_c_index(self) -> None:
        """Build contiguous Float32/Int8 TF-IDF matrix inside native C11 MiniVecEngine."""
        if self._c_index is not None:
            self._c_index.close()
            self._c_index = None

        if not self._use_c_engine or not self.chunks or not self._vocab:
            return

        n_docs = len(self.chunks)
        dim = len(self._vocab)
        flat = array.array("f", [0.0]) * (n_docs * dim)

        for row_idx, chunk in enumerate(self.chunks):
            vec_map = self._tfidf_vector(self._chunk_tokens.get(chunk.chunk_id, []), n_docs)
            base = row_idx * dim
            for term, weight in vec_map.items():
                col = self._vocab.get(term)
                if col is not None:
                    flat[base + col] = weight

        engine = MiniVecEngine(
            dim=dim,
            initial_capacity=max(16, n_docs),
            quantized=self._quantize_c_vectors,
        )
        engine.add_batch(flat, n_docs)
        self._c_index = engine

    def similarity_search(
        self,
        query: str,
        top_k: int = config.DEFAULT_TOP_K,
        mode: RetrievalMode = config.DEFAULT_RETRIEVAL_MODE,
        section_filter: str | None = None,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve top_k relevant chunks using hybrid RRF (default), BM25-only, or dense-only search.
        Optionally filters by SEC section and/or filing source filename.
        """
        if not self.chunks or not query.strip():
            return []

        candidate_k = min(len(self.chunks), max(top_k * 3, 10))

        if mode == "bm25":
            return self._bm25_search(query, top_k=top_k, section_filter=section_filter, source_filter=source_filter)

        if mode == "dense":
            return self._dense_search(query, top_k=top_k, section_filter=section_filter, source_filter=source_filter)

        dense_hits = self._dense_search(query, top_k=candidate_k, section_filter=section_filter, source_filter=source_filter)
        bm25_hits = self._bm25_search(query, top_k=candidate_k, section_filter=section_filter, source_filter=source_filter)

        if not dense_hits and not bm25_hits:
            return []

        return self._reciprocal_rank_fusion(dense_hits, bm25_hits, top_k=top_k)

    def _matches_filters(
        self,
        chunk: FinancialDocumentChunk,
        section_filter: str | None,
        source_filter: str | None,
    ) -> bool:
        if (
            section_filter
            and section_filter.lower() != "all"
            and section_filter.lower() not in chunk.section.lower()
        ):
            return False
        return not (
            source_filter
            and source_filter.lower() != "all"
            and source_filter.lower() not in chunk.source.lower()
        )

    def _dense_search(
        self,
        query: str,
        top_k: int,
        section_filter: str | None = None,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Dense vector search via ChromaDB or normalized TF-IDF cosine fallback."""
        if self._use_chroma and self._chroma_collection is not None:
            conditions: list[dict[str, Any]] = []
            if section_filter and section_filter.lower() != "all":
                matching = [s for s in self.available_sections() if section_filter.lower() in s.lower()]
                if not matching:
                    return []
                conditions.append({"section": matching[0]} if len(matching) == 1 else {"section": {"$in": matching}})
            if source_filter and source_filter.lower() != "all":
                matching_src = [s for s in self.available_sources() if source_filter.lower() in s.lower()]
                if not matching_src:
                    return []
                conditions.append({"source": matching_src[0]} if len(matching_src) == 1 else {"source": {"$in": matching_src}})

            where = None
            if len(conditions) == 1:
                where = conditions[0]
            elif len(conditions) > 1:
                where = {"$and": conditions}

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
                    raw_sim = round(max(0.0, 1.0 - float(distance)), 4)
                    hits.append(
                        {
                            "chunk_id": chunk_id,
                            "text": doc_text,
                            "score": raw_sim,
                            "raw_cosine": raw_sim,
                            "source": meta["source"],
                            "page_number": meta["page_number"],
                            "section": meta["section"],
                            "retriever": "chroma-dense",
                        }
                    )
                return hits

        if self._use_c_engine and self._c_index is not None and self._vocab:
            return self._c_vector_search(
                query,
                top_k=top_k,
                section_filter=section_filter,
                source_filter=source_filter,
            )

        return self._tfidf_cosine_search(query, top_k=top_k, section_filter=section_filter, source_filter=source_filter)

    def _c_vector_search(
        self,
        query: str,
        top_k: int,
        section_filter: str | None = None,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Execute cosine similarity & Top-K selection inside the compiled C11 MiniVec engine."""
        if self._c_index is None or not self._vocab:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        n_docs = len(self.chunks)
        dim = len(self._vocab)
        q_map = self._tfidf_vector(query_tokens, n_docs)
        q_vec = array.array("f", [0.0]) * dim
        non_zero = False
        for term, weight in q_map.items():
            col = self._vocab.get(term)
            if col is not None:
                q_vec[col] = weight
                non_zero = True
        if not non_zero:
            return []

        use_filter = bool(
            (section_filter and section_filter.lower() != "all")
            or (source_filter and source_filter.lower() != "all")
        )
        allowed_mask = (
            bytearray(1 if self._matches_filters(c, section_filter, source_filter) else 0 for c in self.chunks)
            if use_filter
            else None
        )

        raw_hits = self._c_index.search(q_vec, top_k=top_k, allowed_mask=allowed_mask)
        retriever_label = "minivec-c-int8" if self._quantize_c_vectors else "minivec-c"
        results: list[dict[str, Any]] = []
        for idx, score in raw_hits:
            if score <= 0.0:
                continue
            chunk = self.chunks[idx]
            rounded = round(float(score), 4)
            results.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "text": chunk.text,
                    "score": rounded,
                    "raw_cosine": rounded,
                    "source": chunk.source,
                    "page_number": chunk.page_number,
                    "section": chunk.section,
                    "retriever": retriever_label,
                }
            )
        return results

    def _tfidf_cosine_search(
        self,
        query: str,
        top_k: int,
        section_filter: str | None = None,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Zero-dependency TF-IDF cosine similarity fallback."""
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        n_docs = len(self.chunks)
        q_vec = self._tfidf_vector(query_tokens, n_docs)

        scored: list[tuple[float, FinancialDocumentChunk]] = []
        for chunk in self.chunks:
            if not self._matches_filters(chunk, section_filter, source_filter):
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
                "raw_cosine": round(score, 4),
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
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Okapi BM25 lexical scoring with raw un-normalized score retention."""
        query_tokens = self._tokenize(query)
        if not query_tokens or not self.chunks:
            return []

        n_docs = len(self.chunks)
        avg_len = self._avg_doc_len or 1.0
        k1 = config.BM25_K1
        b = config.BM25_B

        scored: list[tuple[float, FinancialDocumentChunk]] = []
        for chunk in self.chunks:
            if not self._matches_filters(chunk, section_filter, source_filter):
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
        """Fuse dense and BM25 ranked lists via Reciprocal Rank Fusion (RRF), preserving raw scores."""
        rrf_k = config.RRF_K
        rrf_scores: dict[str, float] = {}
        hit_payload: dict[str, dict[str, Any]] = {}

        for rank, hit in enumerate(dense_hits, start=1):
            cid = hit["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            hit_payload[cid] = dict(hit)

        for rank, hit in enumerate(bm25_hits, start=1):
            cid = hit["chunk_id"]
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            if cid not in hit_payload:
                hit_payload[cid] = dict(hit)
            else:
                hit_payload[cid]["raw_bm25"] = hit.get("raw_bm25", 0.0)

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
