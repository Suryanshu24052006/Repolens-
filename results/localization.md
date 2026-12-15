Localization on 100 SWE-bench Lite instances (means x 100).

| System | file_r@1 | file_r@5 | file_r@10 | chunk_r@10 | chunk_mrr@10 |
| --- | --- | --- | --- | --- | --- |
| bm25 | 37.0 | 64.0 | 74.0 | 37.8 | 24.8 |
| dense | 38.0 | 70.0 | 81.0 | 43.4 | 28.9 |
| hybrid | 47.0 | 79.0 | 84.0 | 48.8 | 30.8 |
| hybrid+graph | 47.0 | 77.0 | 83.0 | 47.5 | 29.7 |

- hybrid vs bm25, file_r@5: p = 0.0004 (100 paired instances)
- hybrid vs bm25, chunk_mrr@10: p = 0.0709 (100 paired instances)
- hybrid+graph vs hybrid, file_r@5: p = 0.5018 (100 paired instances)
- hybrid+graph vs hybrid, chunk_mrr@10: p = 0.3094 (100 paired instances)
