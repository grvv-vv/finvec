# Financial & SEC 10-K Hybrid RAG Analyst

[![CI](https://github.com/grvv-vv/financial-rag-analyst/actions/workflows/ci.yml/badge.svg)](https://github.com/grvv-vv/financial-rag-analyst/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-blue)
![Hybrid RAG](https://img.shields.io/badge/Retrieval-BM25%20%2B%20Dense%20RRF-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A production-style **Hybrid Retrieval-Augmented Generation (RAG)** system for SEC Form 10-K / 10-Q filings combining **Okapi BM25 + Dense Vector Search via Reciprocal Rank Fusion (RRF)**, section-aligned chunking, **Google Gemini (`gemini-3.5-flash-lite`)** or zero-key extractive synthesis, and **deterministic citation auditing**.

Developed by **Gaurav Chaudhary** ([@grvv-vv](https://github.com/grvv-vv) | `grvv.off@gmail.com`).

---

## System Architecture

```mermaid
flowchart TD
    A["SEC 10-K / 10-Q Filing (PDF / TXT)"] --> B["Section-Aligned Document Loader"]
    B -->|"Paragraph-boundary pages + zero cross-section bleed"| C["Hybrid Vector Store"]
    C --> D["Dense Embeddings (ChromaDB / TF-IDF Cosine)"]
    C --> E["Okapi BM25 Lexical Index"]
    D --> F["Reciprocal Rank Fusion (RRF, k=60) + SEC Section Filter"]
    E --> F
    F --> G["Grounded Synthesizer (Gemini 3.5 Flash Lite / Extractive Fallback)"]
    G --> H["Deterministic Citation Verifier (Audit [1]..[N] Claims)"]
    H --> I["FastAPI REST API & Streamlit Dashboard"]
```

### Key Engineering Highlights
- **Zero Cross-Section Bleed Chunking:** Detects SEC headers (`ITEM 1`, `ITEM 1A`, `ITEM 7`, `ITEM 8`), flushes buffers strictly on section transitions, and breaks plain-text pages cleanly on paragraph boundaries so numerical disclosures are never sliced mid-sentence.
- **True Hybrid Retrieval (BM25 + Dense RRF):** Combines persistent `ChromaDB` (`sentence-transformers/all-MiniLM-L6-v2` cosine index with zero-dependency TF-IDF fallback) and financial-aware **Okapi BM25** via Reciprocal Rank Fusion ($k=60$), plus optional SEC section metadata filtering.
- **Modern Google GenAI SDK + Deterministic Citation Auditor:** Uses `google-genai` (`gemini-3.5-flash-lite`) with graceful extractive fallback and runs `verify_citations()` on every response to flag missing or hallucinated `[N]` citations.
- **Dual Interfaces & Production DevOps:** Serves both a **FastAPI** backend (`/health`, `/sections`, `/query`) and **Streamlit** dashboard, packaged with **Dockerfile** and **GitHub Actions CI** (`ruff`, `pytest`, stdlib unittest, and automated 12-query retrieval benchmarks).

---

## Measured Retrieval Benchmarks (12 Grounded SEC 10-K Queries)

Evaluated automatically via `python evals/run_eval.py` (full logs in [`evals/results.md`](evals/results.md)):

| Retrieval Mode | Fact Recall@3 | Fact Recall@5 | MRR | Citation Validity | p50 Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25 (Lexical)** | 100.0% | 100.0% | 0.861 | 100.0% | 0.18 ms | 0.23 ms |
| **Dense / TF-IDF** | 100.0% | 100.0% | 0.917 | 100.0% | 0.82 ms | 1.05 ms |
| **Hybrid RRF (Default)** | **100.0%** | **100.0%** | **0.917** | **100.0%** | **0.86 ms** | **1.30 ms** |

---

## Quickstart

```bash
git clone https://github.com/grvv-vv/financial-rag-analyst.git
cd financial-rag-analyst

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Optional: Enable Live Gemini 3.5 Synthesis
Copy `.env.example` to `.env` and add your free `GEMINI_API_KEY` from [Google AI Studio](https://aistudio.google.com/apikey). Without a key, the engine automatically runs in deterministic extractive grounded mode.

### Run Streamlit UI, FastAPI Backend, Tests & Benchmark
```bash
# Streamlit Interactive Dashboard (http://localhost:8501)
streamlit run app.py

# FastAPI REST Service (Swagger UI at http://localhost:8000/docs)
uvicorn api.main:app --reload

# Lint, Tests & 12-Query Retrieval Benchmark
ruff check config.py src api evals tests
pytest -v
python evals/run_eval.py
```

### Run With Docker
```bash
docker build -t financial-rag-analyst .
docker run -p 8000:8000 financial-rag-analyst
```

---

## Repository Structure

```text
financial-rag-analyst/
├── src/
│   ├── document_loader.py     # Section-aligned PDF & TXT SEC filing chunker
│   ├── vector_store.py        # ChromaDB + Okapi BM25 + Reciprocal Rank Fusion (RRF)
│   └── rag_engine.py          # Gemini 3.5 / extractive synthesis + citation verifier
├── api/main.py                # FastAPI REST endpoints (/health, /sections, /query)
├── app.py                     # Streamlit dashboard with mode & SEC section filters
├── evals/                     # 12-query SEC 10-K benchmark + results.md/json
├── tests/                     # Pytest + stdlib test suites
├── sample_data/               # Audited 2025 SEC 10-K sample filing
├── .github/workflows/ci.yml   # Automated Ruff + Pytest + Benchmark CI
├── Dockerfile
├── config.py
└── requirements.txt
```

---

## License
Distributed under the **MIT License**. See [LICENSE](LICENSE) for details.
