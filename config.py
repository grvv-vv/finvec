"""
Financial RAG Analyst - Configuration Module
Centralized parameters for chunking, hybrid retrieval (BM25 + Dense RRF), and LLM inference.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "sample_data"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Ensure data directory exists
DATA_DIR.mkdir(parents=True, exist_ok=True)

# Default sample SEC filing path
SAMPLE_FILING_PATH = DATA_DIR / "sec_10k_sample.txt"

# Text chunking configuration (500-char chunks with 100-char overlap preserve SEC table/disclosure context)
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# Hybrid Retrieval settings
DEFAULT_TOP_K = 3
DEFAULT_RETRIEVAL_MODE = "hybrid"  # "hybrid" (BM25 + Vector RRF), "bm25", or "dense"
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_COLLECTION_NAME = "financial_filings"

# LLM Synthesis settings (Google GenAI SDK)
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

# App Metadata
APP_TITLE = "FinVec — C11-Accelerated Financial RAG Engine"
APP_SUBTITLE = "Native C11 Vector Engine (minivec-c) + Okapi BM25 RRF with Abstention & Citation Auditing"
AUTHOR = "Gaurav Chaudhary"
GITHUB_REPO = "https://github.com/grvv-vv/finvec"
