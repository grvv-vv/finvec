# Native C11 Vector Engine (`minivec-c`) CPU Benchmark

- **Platform:** `Windows AMD64 (Python 3.12.10)`
- **Compiler Flags:** `gcc -O3 -std=c11 -Wall -Wextra -Werror`
- **Workload:** Exact Top-10 Cosine Similarity over `384`-dim normalized embeddings

| Corpus Size | Pure Python p50 | C11 Float32 p50 | C11 Int8 p50 | Speedup (F32 / Int8) | F32 RAM → Int8 RAM | Int8 Recall@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **10,000** | 336.82 ms | **1.34 ms** (747 QPS) | **2.46 ms** (406 QPS) | **251.5x / 136.7x** | 14.65 MB → **3.70 MB** (3.96x) | **100.0%** |
| **50,000** | 2269.19 ms | **10.06 ms** (99 QPS) | **17.64 ms** (57 QPS) | **225.5x / 128.6x** | 73.24 MB → **18.50 MB** (3.96x) | **100.0%** |
