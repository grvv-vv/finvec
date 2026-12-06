# SEC 10-K Retrieval & Grounding Benchmark (12 Grounded Analyst Queries)

| Retrieval Mode | Fact Recall@3 | Fact Recall@5 | Section Precision@1 | MRR | Citation Validity | p50 Latency | p95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25** | 100.0% | 100.0% | 66.7% | 0.861 | 100.0% | 0.18 ms | 0.23 ms |
| **DENSE** | 100.0% | 100.0% | 66.7% | 0.917 | 100.0% | 0.82 ms | 1.05 ms |
| **HYBRID** | 100.0% | 100.0% | 66.7% | 0.917 | 100.0% | 0.86 ms | 1.3 ms |
