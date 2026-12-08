# FinVec — C11-Accelerated Financial RAG & Vector Engine

[![Live Demo](https://img.shields.io/badge/Live%20Demo-finvec--rag.streamlit.app-FF4B4B?logo=streamlit&logoColor=white)](https://finvec-rag.streamlit.app/)
[![CI](https://github.com/grvv-vv/finvec/actions/workflows/ci.yml/badge.svg)](https://github.com/grvv-vv/finvec/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)
![C11 Engine](https://img.shields.io/badge/Vector%20Engine-C11%20minivec--c-A8B9CC)
![Hybrid RAG](https://img.shields.io/badge/Retrieval-BM25%20%2B%20C11%20RRF-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A **C11-accelerated Hybrid Retrieval-Augmented Generation (RAG)** system for SEC Form 10-K / 10-Q filings. Pairs a custom **native C11 vector similarity engine (`minivec-c`, compiled with `gcc -O3` and bound via `ctypes`)** + **Okapi BM25 via Reciprocal Rank Fusion (RRF)** with section-aligned chunking, a **deterministic unanswerable-query abstention gate**, **Google Gemini (`gemini-3.5-flash-lite`)** synthesis, and **citation auditing**.

Developed by **Gaurav Chaudhary** ([@grvv-vv](https://github.com/grvv-vv) | `grvv.off@gmail.com`).

---

## System Architecture

```mermaid
flowchart TD
    A["SEC 10-K / 10-Q Filing (PDF / TXT)"] --> B["Section-Aligned Document Loader"]
    B -->|"Paragraph-boundary pages + zero cross-section bleed"| C["Hybrid Vector Store"]
    C --> D["Native C11 Vector Engine (minivec-c via ctypes, F32 / Int8)"]
    C --> E["Okapi BM25 Lexical Index"]
    D --> F["Reciprocal Rank Fusion (RRF, k=60) + Native Mask Filter"]
    E --> F
    F --> G["Deterministic Abstention Gate (Blocks Unanswerable Traps)"]
    G --> H["Grounded Synthesizer (Gemini 3.5 Flash Lite / Extractive)"]
    H --> I["Citation Verifier ([1]..[N] Audit) → FastAPI & Streamlit"]
```

### Key Engineering Highlights
- **Custom Native C11 Vector Engine (`src/c_engine/minivec.c`):** Contiguous cache-friendly Float32 and symmetric **Int8 quantized (3.96× smaller RAM)** storage, 4-way unrolled cosine dot-product loops (`-O3` auto-vectorizable), exact $O(N \log K)$ Top-K min-heap, native per-vector filter masks for SEC section/filing isolation, and binary persistence (`.mvec`). Seamlessly falls back to Python if no C compiler is present.
- **Zero Cross-Section Bleed Chunking:** Detects SEC headers (`ITEM 1`, `ITEM 1A`, `ITEM 7`, `ITEM 8`), flushes strictly on section transitions, and breaks pages on paragraph boundaries so financial tables are never sliced mid-sentence.
- **Deterministic Abstention Gate & Citation Auditor:** Retains un-normalized raw BM25 and cosine scores through RRF and refuses to fabricate cited answers when asked unanswerable questions (e.g., undisclosed CEO name, dividend, share buyback, HQ address), achieving **100% abstention accuracy**.
- **Multi-Filing FastAPI Service & CI:** Exposes `/health`, `/files`, `/sections`, `/upload` (10 MB cap, `.pdf`/`.txt`), and `/query` (`section_filter` + `source_filter`), verified in GitHub Actions CI (`gcc -O3 -Werror` C build, `ruff`, `15` pytest tests, stdlib unittest, and 16-query benchmark).

---

## Native C11 (`minivec-c`) vs. Pure Python CPU Benchmark

Measured via `python evals/bench_c_engine.py` on `384`-dimensional L2-normalized embeddings, exact Top-10 cosine search (`gcc -O3 -std=c11 -Wall -Wextra -Werror`, full logs in [`evals/c_engine_benchmark.md`](evals/c_engine_benchmark.md)):

| Corpus Size | Pure Python p50 | C11 Float32 p50 | C11 Int8 p50 | Speedup (F32 / Int8) | F32 RAM → Int8 RAM | Int8 Recall@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **10,000** | 336.82 ms | **1.34 ms** (747 QPS) | **2.46 ms** (406 QPS) | **251.5× / 136.7×** | 14.65 MB → **3.70 MB** (3.96×) | **100.0%** |
| **50,000** | 2269.19 ms | **10.06 ms** (99 QPS) | **17.64 ms** (57 QPS) | **225.5× / 128.6×** | 73.24 MB → **18.50 MB** (3.96×) | **100.0%** |

---

## Measured SEC 10-K RAG Benchmarks (16 Queries: 12 Grounded + 4 Unanswerable Traps)

Evaluated automatically via `python evals/run_eval.py` (full logs in [`evals/results.md`](evals/results.md)):

| Retrieval Mode | Fact Recall@3 | Fact Recall@5 | MRR | Citation Validity | Abstention Accuracy (4 Traps) | p50 Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Lexical)** | 100.0% | 100.0% | 0.861 | 100.0% | 100.0% | 0.17 ms | 0.42 ms |
| **Dense (`minivec-c` C11)** | 100.0% | 100.0% | 0.861 | 100.0% | 100.0% | **0.05 ms** | **0.18 ms** |
| **Hybrid RRF (Default)** | **100.0%** | **100.0%** | **0.861** | **100.0%** | **100.0%** | **0.27 ms** | **0.36 ms** |

---

## Quickstart

```bash
git clone https://github.com/grvv-vv/finvec.git
cd finvec

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt

# Compile the native C11 vector search engine (minivec.dll / libminivec.so)
python src/c_engine/build.py
```

### Optional: Enable Live Gemini 3.5 Synthesis
Copy `.env.example` to `.env` and add your free `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey). Without a key, the engine runs in deterministic extractive grounded mode.

### Run Streamlit UI, FastAPI Backend, Tests & Benchmarks
```bash
# Streamlit Interactive Dashboard (http://localhost:8501)
streamlit run app.py

# FastAPI REST Service (Swagger UI at http://localhost:8000/docs)
uvicorn api.main:app --reload

# Lint, 15 Pytest Tests, 16-Query RAG Benchmark & C11 Speed Benchmark
ruff check config.py src api evals tests
pytest -v
python evals/run_eval.py
python evals/bench_c_engine.py
```

### Run With Docker
```bash
docker build -t finvec .
docker run -p 8000:8000 finvec
```

---

## Repository Structure

```text
finvec/
├── src/
│   ├── c_engine/
│   │   ├── minivec.h & minivec.c  # C11 Float32/Int8 vector search, min-heap, binary I/O
│   │   ├── bindings.py            # Zero-copy Python ctypes FFI bindings
│   │   └── build.py               # Cross-platform gcc/clang -O3 builder
│   ├── document_loader.py         # Section-aligned PDF & TXT SEC filing chunker
│   ├── vector_store.py            # C11 minivec-c + Okapi BM25 + RRF + multi-filing filter
│   └── rag_engine.py              # Abstention gate, Gemini 3.5 synthesis, citation verifier
├── api/main.py                    # FastAPI REST API (/health, /files, /sections, /upload, /query)
├── app.py                         # Streamlit dashboard with live engine & citation audit badges
├── evals/                         # 16-query SEC benchmark + C11 50k-vector CPU benchmark
├── tests/                         # C11 parity/quantization + RAG/API pytest & unittest suites
├── sample_data/                   # Audited 2025 SEC 10-K sample filing
├── .github/workflows/ci.yml       # C11 gcc -Werror build + Ruff + Pytest + Benchmark CI
├── Dockerfile
├── config.py
└── requirements.txt
```

---

## License
Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.
