"""Unit and integration tests for the native C11 vector search engine (`minivec-c`)."""

from __future__ import annotations

import array
import math
import random
from pathlib import Path

import pytest

import config
from src.c_engine import MiniVecEngine, is_c_engine_available
from src.rag_engine import FinancialRAGEngine
from src.vector_store import FinancialVectorStore


def _py_cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 1e-12 and nb > 1e-12 else 0.0


@pytest.mark.skipif(not is_c_engine_available(), reason="Native C library not compiled")
def test_c_engine_f32_exact_parity_with_python():
    rng = random.Random(42)
    dim = 64
    n_vecs = 250
    vectors = [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(n_vecs)]
    query = [rng.uniform(-1.0, 1.0) for _ in range(dim)]

    flat = array.array("f")
    for vec in vectors:
        flat.extend(vec)

    with MiniVecEngine(dim=dim, initial_capacity=n_vecs, quantized=False) as idx:
        assert idx.add_batch(flat, n_vecs) == n_vecs
        assert len(idx) == n_vecs
        assert idx.memory_bytes == n_vecs * dim * 4

        c_hits = idx.search(query, top_k=10)

    py_scored = sorted(
        [(i, _py_cosine(query, vec)) for i, vec in enumerate(vectors)],
        key=lambda item: item[1],
        reverse=True,
    )[:10]

    assert [i for i, _ in c_hits] == [i for i, _ in py_scored]
    for (_, c_score), (_, py_score) in zip(c_hits, py_scored, strict=True):
        assert abs(c_score - py_score) < 1e-5


@pytest.mark.skipif(not is_c_engine_available(), reason="Native C library not compiled")
def test_c_engine_int8_quantization_compression_and_recall():
    rng = random.Random(7)
    dim = 128
    n_vecs = 400
    vectors = [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(n_vecs)]
    flat = array.array("f")
    for vec in vectors:
        flat.extend(vec)

    with (
        MiniVecEngine(dim=dim, initial_capacity=n_vecs, quantized=False) as f32_idx,
        MiniVecEngine(dim=dim, initial_capacity=n_vecs, quantized=True) as i8_idx,
    ):
        f32_idx.add_batch(flat, n_vecs)
        i8_idx.add_batch(flat, n_vecs)

        compression_ratio = f32_idx.memory_bytes / i8_idx.memory_bytes
        assert compression_ratio > 3.8  # ~3.9x smaller (1 byte/dim + 4-byte scale vs 4 bytes/dim)

        hits_overlap = 0
        queries = [[rng.uniform(-1.0, 1.0) for _ in range(dim)] for _ in range(20)]
        for q in queries:
            truth = {i for i, _ in f32_idx.search(q, top_k=10)}
            approx = {i for i, _ in i8_idx.search(q, top_k=10)}
            hits_overlap += len(truth & approx)

        recall_at_10 = hits_overlap / (20 * 10)
        assert recall_at_10 >= 0.90


@pytest.mark.skipif(not is_c_engine_available(), reason="Native C library not compiled")
def test_c_engine_native_filter_mask_and_binary_persistence(tmp_path: Path):
    dim = 4
    with MiniVecEngine(dim=dim, quantized=False) as idx:
        idx.add([1.0, 0.0, 0.0, 0.0])  # id 0 (exact match)
        idx.add([0.9, 0.4, 0.0, 0.0])  # id 1 (second best)
        idx.add([0.0, 1.0, 0.0, 0.0])  # id 2 (orthogonal)
        idx.add([0.0, 0.0, 0.0, 0.0])  # id 3 (zero norm — skipped)

        # Mask out id 0 -> id 1 must become top hit
        masked = idx.search([1.0, 0.0, 0.0, 0.0], top_k=3, allowed_mask=bytearray([0, 1, 1, 1]))
        assert masked[0][0] == 1
        assert all(vec_id != 0 and vec_id != 3 for vec_id, _ in masked)

        save_path = tmp_path / "index.mvec"
        idx.save(save_path)

    with MiniVecEngine.load(save_path) as reloaded:
        assert reloaded.count == 4
        assert reloaded.dim == dim
        unmasked = reloaded.search([1.0, 0.0, 0.0, 0.0], top_k=2)
        assert unmasked[0][0] == 0
        assert abs(unmasked[0][1] - 1.0) < 1e-5


@pytest.mark.skipif(not is_c_engine_available(), reason="Native C library not compiled")
def test_c_engine_edge_cases():
    with MiniVecEngine(dim=3) as idx:
        assert idx.search([1.0, 0.0, 0.0], top_k=5) == []
        idx.add([1.0, 0.0, 0.0])
        assert idx.search([0.0, 0.0, 0.0], top_k=5) == []

        with pytest.raises(ValueError):
            idx.add([1.0, 2.0])
        with pytest.raises(ValueError):
            idx.search([1.0, 0.0, 0.0], top_k=0)
        with pytest.raises(ValueError):
            idx.search([1.0, 0.0, 0.0], top_k=1, allowed_mask=bytearray([1, 1]))


@pytest.mark.skipif(not is_c_engine_available(), reason="Native C library not compiled")
def test_financial_vector_store_uses_c_native_and_matches_python_fallback():
    c_store = FinancialVectorStore(use_chroma=False, use_c_engine=True)
    py_store = FinancialVectorStore(use_chroma=False, use_c_engine=False)

    c_rag = FinancialRAGEngine(vector_store=c_store)
    py_rag = FinancialRAGEngine(vector_store=py_store)

    c_rag.index_document(str(config.SAMPLE_FILING_PATH))
    py_rag.index_document(str(config.SAMPLE_FILING_PATH))

    assert c_store.vector_backend == "c-native-f32"
    assert py_store.vector_backend == "python-tfidf"

    query = "What was total consolidated revenue and operating income in fiscal 2025?"
    c_hits = c_store.similarity_search(query, top_k=3, mode="dense")
    py_hits = py_store.similarity_search(query, top_k=3, mode="dense")

    assert c_hits[0]["retriever"] == "minivec-c"
    assert [h["chunk_id"] for h in c_hits] == [h["chunk_id"] for h in py_hits]

    ans = c_rag.answer_query(query, top_k=3, use_llm=False)
    assert ans["vector_backend"] == "c-native-f32"
    assert ans["abstained"] is False
    assert ans["citation_audit"]["citation_validity_pct"] == 100.0
