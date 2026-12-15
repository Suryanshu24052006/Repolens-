# Stress test and sample-file check

No LLM calls: this exercises indexing, search and the agent's tools. Reproduce with `python scripts/stress_core.py`.

## Sample project with known answers

A 4-file sample bank project. The right function ranks **first for 7 of 8** questions and in the **top 3 for 7 of 8** with keyword search (BM25); with hybrid search, **first for 7** and **top 3 for 8**. The agent's `read` returned the exact lines and `neighbors` found that `transfer` calls `withdraw` and `deposit`.

| Question | Should find | BM25 rank | Hybrid rank |
| --- | --- | --- | --- |
| How do I add money to an account? | `Account.deposit` | 1 | 1 |
| What stops a withdrawal from going below the minimum balance? | `Account.withdraw` | 4 | 2 |
| How is monthly interest calculated? | `monthly_interest` | 1 | 1 |
| How is money moved between two accounts? | `transfer` | 1 | 1 |
| Which error is raised when there are not enough funds? | `InsufficientFunds` | 1 | 1 |
| How is a CSV statement exported? | `export_statement` | 1 | 1 |
| Can a deposit be negative? | `Account.deposit` | 1 | 1 |
| Where is the account owner stored? | `Account.__init__` | 1 | 1 |

## Load

- Indexed RepoLens's own source: 16 files, 136 chunks in 0.92 s.
- 1,000 queries (14 hostile: empty, 5,000 characters, SQL and script injection, path traversal, emoji, Japanese) x modes bm25, dense, hybrid, hybrid+graph = 4,000 searches on 16 threads in 129.5 s.
- One search at a time (laptop CPU, 100 queries per mode): bm25 median 0.1 ms, 95th percentile 0.1 ms; dense median 16.0 ms, 95th percentile 33.6 ms; hybrid median 18.6 ms, 95th percentile 31.5 ms; hybrid+graph median 25.6 ms, 95th percentile 32.7 ms.
- Under load (16 threads sharing one CPU embedding model): median 678 ms, 95th percentile 833 ms, max 1072 ms per search; queries queue but none fail.
- **Errors: 0** (every returned location checked to be a real line range).
- Agent tools fuzzed with 500 malformed calls: **0 crashes** (each must come back as an `ERROR:` message the model can read).
