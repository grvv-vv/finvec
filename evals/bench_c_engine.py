"""
Benchmark: Pure Python vs. Native C11 (`minivec-c` Float32 & Int8) Vector Search Engine.

Measures real CPU latency (p50 ms), throughput (QPS), speedup factor, vector RAM footprint,
and Int8 Recall@10 on 384-dimensional embeddings (matching MiniLM / sentence-transformers).
Outputs structured results to `evals/c_engine_benchmark.json` and `evals/c_engine_benchmark.md`.
"""

from __future__ import annotations

import array
import heapq
import json
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.c_engine import MiniVecEngine, build_c_engine, is_c_engine_available

RESULTS_JSON = Path(__file__).resolve().parent / "c_engine_benchmark.json"
RESULTS_MD = Path(__file__).resolve().parent / "c_engine_benchmark.md"


def _pure_python_search(
    normalized_vecs: list[list[float]],
    query_unit: list[float],
    top_k: int,
) -> list[tuple[int, float]]:
    """Standard pure-Python cosine similarity search over L2-normalized vectors."""
    heap: list[tuple[float, int]] = []
    for idx, vec in enumerate(normalized_vecs):
        dot = sum(a * b for a, b in zip(query_unit, vec, strict=False))
        if len(heap) < top_k:
            heapq.heappush(heap, (dot, idx))
        elif dot > heap[0][0]:
            heapq.heapreplace(heap, (dot, idx))
    heap.sort(reverse=True)
    return [(idx, score) for score, idx in heap]


def _generate_corpus(n_vecs: int, dim: int, seed: int) -> tuple[array.array, list[list[float]]]:
    """Generate deterministic L2-normalized float32 embeddings."""
    rng = random.Random(seed)
    flat = array.array("f", [0.0]) * (n_vecs * dim)
    py_vecs: list[list[float]] = []

    for i in range(n_vecs):
        raw = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(v * v for v in raw)) or 1.0
        inv = 1.0 / norm
        unit = [v * inv for v in raw]
        py_vecs.append(unit)
        base = i * dim
        for j, val in enumerate(unit):
            flat[base + j] = val
    return flat, py_vecs


def run_benchmark(
    sizes: tuple[int, ...] = (10_000, 50_000),
    dim: int = 384,
    top_k: int = 10,
    n_queries: int = 10,
) -> dict:
    if not is_c_engine_available():
        build_c_engine(verbose=True)

    rng = random.Random(2026)
    raw_queries: list[list[float]] = []
    q_arrays: list[array.array] = []
    for _ in range(n_queries):
        q = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(v * v for v in q)) or 1.0
        unit = [v / norm for v in q]
        raw_queries.append(unit)
        q_arrays.append(array.array("f", unit))

    rows: list[dict] = []
    for n_vecs in sizes:
        print(f"Generating {n_vecs:,} x {dim}-dim normalized vectors...")
        flat, py_vecs = _generate_corpus(n_vecs, dim, seed=42 + n_vecs)

        with (
            MiniVecEngine(dim=dim, initial_capacity=n_vecs, quantized=False) as c_f32,
            MiniVecEngine(dim=dim, initial_capacity=n_vecs, quantized=True) as c_i8,
        ):
            t0 = time.perf_counter()
            c_f32.add_batch(flat, n_vecs)
            ingest_f32_ms = round((time.perf_counter() - t0) * 1000, 2)

            t0 = time.perf_counter()
            c_i8.add_batch(flat, n_vecs)
            ingest_i8_ms = round((time.perf_counter() - t0) * 1000, 2)

            # Warmup C caches
            _ = c_f32.search(q_arrays[0], top_k=top_k)
            _ = c_i8.search(q_arrays[0], top_k=top_k)

            # Pure Python benchmark (run 3 queries for large corpora to keep runtime practical)
            py_sample_count = min(n_queries, 3 if n_vecs >= 50_000 else 5)
            py_latencies: list[float] = []
            for q in raw_queries[:py_sample_count]:
                ts = time.perf_counter()
                _pure_python_search(py_vecs, q, top_k=top_k)
                py_latencies.append((time.perf_counter() - ts) * 1000)
            py_p50 = round(statistics.median(py_latencies), 3)

            # C Float32 benchmark
            f32_latencies: list[float] = []
            f32_truth: list[set[int]] = []
            for q_arr in q_arrays:
                ts = time.perf_counter()
                hits = c_f32.search(q_arr, top_k=top_k)
                f32_latencies.append((time.perf_counter() - ts) * 1000)
                f32_truth.append({idx for idx, _ in hits})
            f32_p50 = round(statistics.median(f32_latencies), 3)

            # C Int8 benchmark + Recall@K accuracy vs exact Float32
            i8_latencies: list[float] = []
            overlap = 0
            for q_arr, truth_set in zip(q_arrays, f32_truth, strict=True):
                ts = time.perf_counter()
                hits = c_i8.search(q_arr, top_k=top_k)
                i8_latencies.append((time.perf_counter() - ts) * 1000)
                overlap += len(truth_set & {idx for idx, _ in hits})
            i8_p50 = round(statistics.median(i8_latencies), 3)
            i8_recall = round(100.0 * overlap / (n_queries * top_k), 1)

            f32_mb = round(c_f32.memory_bytes / (1024 * 1024), 2)
            i8_mb = round(c_i8.memory_bytes / (1024 * 1024), 2)

            rows.append(
                {
                    "num_vectors": n_vecs,
                    "dim": dim,
                    "top_k": top_k,
                    "pure_python_p50_ms": py_p50,
                    "c_f32_p50_ms": f32_p50,
                    "c_int8_p50_ms": i8_p50,
                    "c_f32_speedup_vs_python": round(py_p50 / max(f32_p50, 1e-6), 1),
                    "c_int8_speedup_vs_python": round(py_p50 / max(i8_p50, 1e-6), 1),
                    "c_f32_qps": round(1000.0 / max(f32_p50, 1e-6), 1),
                    "c_int8_qps": round(1000.0 / max(i8_p50, 1e-6), 1),
                    "c_f32_memory_mb": f32_mb,
                    "c_int8_memory_mb": i8_mb,
                    "ram_compression_ratio": round(c_f32.memory_bytes / max(c_i8.memory_bytes, 1), 2),
                    "c_int8_recall_at_k_pct": i8_recall,
                    "ingest_f32_ms": ingest_f32_ms,
                    "ingest_int8_ms": ingest_i8_ms,
                }
            )

    payload = {
        "platform": f"{platform.system()} {platform.machine()} (Python {platform.python_version()})",
        "compiler_flags": "gcc -O3 -std=c11 -Wall -Wextra -Werror",
        "dim": dim,
        "top_k": top_k,
        "benchmarks": rows,
    }
    RESULTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md = [
        "# Native C11 Vector Engine (`minivec-c`) CPU Benchmark",
        "",
        f"- **Platform:** `{payload['platform']}`",
        f"- **Compiler Flags:** `{payload['compiler_flags']}`",
        f"- **Workload:** Exact Top-{top_k} Cosine Similarity over `{dim}`-dim normalized embeddings",
        "",
        "| Corpus Size | Pure Python p50 | C11 Float32 p50 | C11 Int8 p50 | Speedup (F32 / Int8) | F32 RAM → Int8 RAM | Int8 Recall@10 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md.append(
            f"| **{r['num_vectors']:,}** | {r['pure_python_p50_ms']:.2f} ms | "
            f"**{r['c_f32_p50_ms']:.2f} ms** ({r['c_f32_qps']:.0f} QPS) | "
            f"**{r['c_int8_p50_ms']:.2f} ms** ({r['c_int8_qps']:.0f} QPS) | "
            f"**{r['c_f32_speedup_vs_python']}x / {r['c_int8_speedup_vs_python']}x** | "
            f"{r['c_f32_memory_mb']:.2f} MB → **{r['c_int8_memory_mb']:.2f} MB** ({r['ram_compression_ratio']}x) | "
            f"**{r['c_int8_recall_at_k_pct']:.1f}%** |"
        )
    RESULTS_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = run_benchmark()
    print("\n" + RESULTS_MD.read_text(encoding="utf-8"))
