# RepoLens: does a code graph actually help an LLM answer questions about a repo?

[![tests](https://github.com/Suryanshu24052006/Repolens-/actions/workflows/ci.yml/badge.svg)](https://github.com/Suryanshu24052006/Repolens-/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![benchmark](https://img.shields.io/badge/SWE--bench%20Lite-100%20issues-purple)
[![ruff](https://img.shields.io/badge/lint-ruff-261230)](https://github.com/astral-sh/ruff)
![license](https://img.shields.io/badge/license-MIT-green)

**[Live demo + project website](https://suryanshu24052006.github.io/Repolens-/)** (runs in your browser, no sign-up) · **[Interactive architecture diagram (GitDiagram)](https://gitdiagram.com/Suryanshu24052006/Repolens-)**

[![RepoLens live demo: ask a question, get matching code with exact line numbers and call-graph links](docs/search.png)](https://suryanshu24052006.github.io/Repolens-/#demo)

**In 30 seconds**
- Ask a question about any Python repo; the answer cites `file:line` for every claim, and each
  claim is checked against the lines it cites by a second LLM call.
- The LLM works as an agent with three tools: `search` (BM25 + embeddings, fused with RRF),
  `read` (exact numbered lines) and `neighbors` (the import and call graph, built with `ast`).
- Two benchmarks measure whether the graph and the agent are worth their cost, with paired
  significance tests: **localization** on SWE-bench Lite (does it find the code a real fix
  changed?) and **answering** on hand-written questions with gold line ranges.
- **Finding:** on 100 SWE-bench Lite issues, hybrid search beats BM25 by +15 points file recall@5 (p = 0.0004),
  while adding the code graph does *not* help (p = 0.50) ([results](#results)).
- **Agent vs one-shot RAG (45 questions):** the agent's claims are supported by the cited lines 51% of the time vs
  46% for one-shot hybrid RAG, a gap that is not significant (p = 0.41), at 2.6× the tokens: simple hybrid RAG is the
  better buy ([answering results](#results)).
- No LangChain, no vector database: every retrieval step is a few readable lines. 68 Python and 9 JavaScript tests, a
  stress test and a ruff lint run in CI, and the benchmark resumes after a crash and shards across parallel GitHub Actions jobs.

Plenty of tools let you "chat with your repo". Very few publish numbers. RepoLens is built around
the question an engineering team would ask before adopting one: **is graph-aware, agentic
retrieval better than plain RAG, by how much, and is the difference real?**

## Results

[![Results on 100 SWE-bench Lite issues: hybrid search finds the fixed file in the top 5 for 79% of issues against 64% for BM25; the call graph adds nothing; the agent matches one-shot RAG at 2.6× the cost](docs/results.png)](https://suryanshu24052006.github.io/Repolens-/#results)

**Localization** on 100 randomly sampled SWE-bench Lite issues (seed 0; bge-small embeddings; 20 parallel
GitHub Actions jobs, [run](https://github.com/Suryanshu24052006/Repolens-/actions/runs/49331208925); raw rows in
[`results/localization.jsonl`](results/localization.jsonl)). Given only the issue text, does search find the code the
merged fix changed? Recall@k is the share of issues where a changed file (or function) is in the top k.

| System | File R@1 | File R@5 | File R@10 | Function R@10 | Function MRR@10 |
| --- | --- | --- | --- | --- | --- |
| BM25 (code tokens) | 37.0 | 64.0 | 74.0 | 37.8 | 24.8 |
| Dense (bge-small) | 38.0 | 70.0 | 81.0 | 43.4 | 28.9 |
| **Hybrid (RRF)** | **47.0** | **79.0** | **84.0** | **48.8** | **30.8** |
| Hybrid + graph | 47.0 | 77.0 | 83.0 | 47.5 | 29.7 |

Paired comparisons over the same 100 issues: randomization-test p-values, 95% bootstrap confidence
intervals, and how many issues each system won and lost
([full analysis](results/analysis.md), `python -m repolens.evals.analysis results/localization.jsonl`):

| Comparison | Metric | Δ (points) | 95% CI | p | Wins / losses |
| --- | --- | --- | --- | --- | --- |
| Hybrid vs BM25 | File R@5 | **+15.0** | [+7.0, +23.0] | **0.0004** | 17 / 2 |
| Hybrid vs BM25 | Function MRR@10 | +6.0 | [−0.3, +12.6] | 0.071 | 32 / 13 |
| Hybrid + graph vs hybrid | File R@5 | −2.0 | [−5.0, 0.0] | 0.50 | 0 / 2 |
| Hybrid + graph vs hybrid | Function MRR@10 | −1.0 | [−2.8, +1.0] | 0.31 | 5 / 24 |

**What the numbers say**
- **Hybrid search is clearly the best retriever.** Fusing BM25 and embeddings puts a changed file in the top 5 for
  79% of issues, against 64% for BM25 alone: +15 points, significant at p < 0.001. It also wins at rank 1 (47% vs 37%).
- **The call/import graph does not help retrieval, and slightly hurts function ranking.** It never moved a
  missed file into the top 5 (0 wins, 2 losses). At function level it lost on 24 issues and won on 5: interleaving
  neighbours pushes the directly matching function further down, and issues describe symptoms, so a matching
  function's callers and callees are rarely where the fix lands. Conclusion: keep the graph as an agent tool for
  reading around a hit (`neighbors`), not as a ranking signal.
- **Where it fails.** By repository, hybrid file R@5 ranges from 91% on matplotlib (11 issues) to 75–79% on django
  and sympy, which make up 62 of the 100 issues: large repos with many similarly named modules. Hybrid beat dense on
  9 issues and never lost to it.
- **Function-level localization is about half solved.** The best system ranks a changed function in its top 10 for
  49% of issues; file-level search is far more reliable.

**Answering benchmark: is the agent worth it?** 45 hand-written questions over two repos (30 on finseek, 15 on
[pallets/itsdangerous](https://github.com/pallets/itsdangerous)), each with gold line ranges at a pinned commit; 3 are
deliberately unanswerable (the right answer is "not in this repo"). Both systems answer every question with
`qwen3.8-27b` on Groq; each answer must cite `file:line`, and a second model (`gpt-oss-20b`) judges every cited claim
against the lines it cites. Raw rows: [`results/answering_qwen.jsonl`](results/answering_qwen.jsonl).

| `qwen3.8-27b`, 45 questions | Citation hits gold | Claims supported by cited lines | "Not in this repo" correct | Tokens / answer | Seconds / answer |
| --- | --- | --- | --- | --- | --- |
| **One-shot RAG** (hybrid top 8, one call) | 93.3% | 46.2% | **3 of 3** | **2,487** | **18.6** |
| Agent (search / read / neighbors tools) | 95.6% | 50.7% | 1 of 3 | 6,442 | 49.0 |

Paired over the same 45 questions: supported claims +4.4 points for the agent (95% CI [−6.3, +14.4], p = 0.41;
25 wins, 13 losses), citation hit +2.2 points (p = 1.0).

- **The agent does not pay for itself.** It cites the right code about as often as one-shot RAG and its claims are
  not significantly better grounded, while it costs 2.6× the tokens and 2.6× the time. This matches the localization
  result: a good hybrid retriever does the heavy lifting, and extra machinery on top (the graph, the agent loop)
  adds cost without a measurable gain.
- **One-shot RAG is better at saying "I don't know".** It answered "not in this repo" on all 3 unanswerable questions;
  the agent, which keeps searching until it finds something, did so once.
- **About half of cited claims fail the check for both systems.** A correct citation is not a correct claim, which is
  why every claim is verified: the checker flags each unsupported sentence instead of trusting the citation.
- **Hardening from the live run.** The first run against a strict provider exposed four failure modes that offline
  tests had missed, each now fixed with a regression test: a model calling `read` without line numbers, a model
  calling a tool after being told to answer, a provider rejecting a malformed tool call outright (the error is now
  fed back so the model corrects the call), and free-tier rate limits (the client waits as asked, and the benchmark
  resumes from its log and stops cleanly at a daily quota). Whole-repo-in-context could not run: one request exceeds
  the free tier's 8,000 tokens per minute.

### Stress test and sample-project check

[`scripts/stress_core.py`](scripts/stress_core.py) needs no LLM and reruns on every push in CI (full report:
[results/stress.md](results/stress.md)).

- **Sample project with known answers** (a small bank app, 8 questions): hybrid search ranks the right function
  first for 7 and in the top 3 for all 8; keyword search alone misses one ("what stops a withdrawal going below the
  minimum balance" ranks 4th).
- **Load:** 1,000 queries, including 14 hostile ones (empty, 5,000 characters, SQL and script injection, path
  traversal, emoji, Japanese), through all four search modes on 16 threads: **0 errors**, every returned
  `file:line` range real. One search takes 0.1 ms (keyword) to about 20 ms (hybrid) on a laptop CPU.
- **Fuzzing:** 500 malformed tool calls to the agent's tools: **0 crashes**; each comes back as an error message
  the model can read and recover from.
- **Bug it found:** the call graph missed calls on typed parameters (`def transfer(src: Account)` then
  `src.withdraw()`). Fixed using the type annotation, with a regression test. The localization numbers above were
  measured before this fix.

## How it works

```mermaid
flowchart LR
  R[Repo] --> C[ast chunks: functions, methods, classes]
  C --> G[Import + call graph]
  C --> B[BM25 on code tokens]
  C --> D[Dense embeddings]
  Q[Question] --> A{Agent}
  A -- search --> H[RRF hybrid + 1-hop graph expansion]
  A -- read --> L[Numbered lines]
  A -- neighbors --> G
  A --> ANS[Answer with file:line citations]
  ANS --> V{Each claim checked against cited lines}
```

**Chunks.** `ast` splits each file into a module header, class headers, functions and methods,
each with exact line ranges. Files that don't parse, aren't UTF-8, are over 1 MB, or live in
vendored folders are skipped with a warning.

**Graph.** Edges for imports, calls and "defined in". A call is resolved through the caller's
imports first, then `self.method`, then the same module; a bare name defined in several places
is linked only when there are at most 3 candidates (otherwise it is too ambiguous to guess).

**Search.** BM25 splits identifiers (`applyTax` → `applytax apply tax`), dense search is a dot
product over normalised embeddings, and RRF fuses the two rankings. `hybrid+graph` keeps
the hybrid ranking and, after each hit, inserts its first unseen call or import neighbour
(at most half of the k slots go to neighbours).

**Agent and checks.** The LLM gets at most 6 tool steps, then must answer. It must cite every
sentence or reply `NOT FOUND`. Each sentence is then judged against the lines it cites:
supported, unsupported, no citation, invalid citation (the lines don't exist), or unknown.

## Quick start

```bash
pip install -e ".[embed,demo,dev]"
export REPOLENS_BASE_URL=...  REPOLENS_API_KEY=...  REPOLENS_MODEL=...   # any OpenAI-compatible endpoint
repolens index https://github.com/Suryanshu24052006/finseek --out ix/finseek
repolens ask "How are hard negatives mined?" --index ix/finseek
REPOLENS_INDEXES="finseek=ix/finseek" python app.py      # demo at http://127.0.0.1:7860
pytest                                                  # offline: no network, no model downloads

pip install -e ".[eval]"
repolens eval localize --n 100 --systems bm25,dense,hybrid,hybrid+graph,agent --model $REPOLENS_MODEL
repolens eval answer --models model-a,model-b --systems agent,hybrid-single,longctx --prices prices.json
python scripts/check_questions.py                       # every gold range exists at its pinned commit
python scripts/judge_audit.py sample results/answering_qwen.jsonl   # claims + code to label by hand; then: score
```

`--no-dense` on `index` gives keyword-only search with no embedding model download.

The localization run resumes: re-run the same command after a crash or Ctrl+C and it skips results already in
`results/localization.jsonl` (`--fresh` starts over). To run it in the cloud instead, push the repo to GitHub and
start **Actions → localization benchmark → Run workflow**: it splits the sample across parallel jobs (`--shard I/N`)
on free CPU runners and merges them (`--merge`) into a `localization-report` artifact.

## Repository layout

```
src/repolens/  chunking.py   ast chunks with exact line ranges
               graph.py      import / call / defined-in graph
               sparse.py     BM25 on code tokens, RRF
               dense.py      embedding index
               index.py      RepoIndex: search modes, read, save/load
               llm.py        OpenAI-compatible client with tool calls
               agent.py      the tool loop and the Answer record
               citations.py  file:line parsing
               verify.py     per-claim checks with an LLM judge
               cli.py        repolens index | ask | eval
               evals/        SWE-bench localization, answering benchmark, error analysis
app.py         Gradio demo
site/          project website (published to the gh-pages branch)
docs/          design.md: goals, approaches considered, evaluation design
results/       localization.jsonl (raw rows), localization.md, analysis.md
data/          questions.jsonl (gold file:line ranges, pinned commits)
tests/         offline unit tests with a tiny fixture repo and a scripted LLM
```

## Limitations

- Python only (by design for v1).
- Call resolution is by name; dynamic dispatch, decorators that wrap calls and `getattr` are missed.
- A SWE-bench gold patch shows where one fix went, not every relevant location, so localization
  recall is a lower bound.
- The claim judge is itself an LLM (`gpt-oss-20b`); its verdicts are not checked against human labels.
- The answering benchmark uses one answering model and two small repos (45 questions); results on large codebases
  rest on the SWE-bench localization benchmark.

## Prior art

| Project | What it does | How RepoLens differs |
| --- | --- | --- |
| Graphify-Labs/graphify | Codebase to queryable knowledge graph | Publishes no localization benchmark |
| vitali87/code-graph-rag | Graph RAG for monorepos | No measured graph-vs-plain comparison |
| zilliztech/claude-context | Code-search MCP for agents | Retrieval only, no checked citations |
| Storia-AI/sage | Chat with a codebase | No evaluation |
