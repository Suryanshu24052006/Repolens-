# RepoLens: does a code graph actually help an LLM answer questions about a repo?

[![tests](https://github.com/Suryanshu24052006/Repolens-/actions/workflows/ci.yml/badge.svg)](https://github.com/Suryanshu24052006/Repolens-/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)
![benchmark](https://img.shields.io/badge/SWE--bench%20Lite-100%20issues-purple)
[![ruff](https://img.shields.io/badge/lint-ruff-261230)](https://github.com/astral-sh/ruff)
![license](https://img.shields.io/badge/license-MIT-green)

**[Live demo + project website](https://suryanshu24052006.github.io/Repolens-/)** (runs in your browser, no sign-up) · **[Interactive architecture diagram (GitDiagram)](https://gitdiagram.com/Suryanshu24052006/Repolens-)**

[![RepoLens live demo: ask a question, get matching code with exact line numbers and call-graph links](docs/search.png)](https://suryanshu24052006.github.io/Repolens-/#demo)

**In 30 seconds**
- Ask about any Python repo; every claim in the answer cites `file:line` and is checked against those lines by a
  second LLM.
- An agent with three tools: `search` (BM25 + embeddings, RRF), `read` (numbered lines), `neighbors` (`ast` call graph).
- **Finding 1:** on 100 SWE-bench Lite issues, hybrid search beats BM25 by +15 points file recall@5 (p = 0.0004);
  adding the code graph does *not* help (p = 0.50).
- **Finding 2:** on 45 hand-written questions, the agent's claims are better grounded than one-shot hybrid RAG's (51% vs
  40% supported, p = 0.019), but it costs 2.6× the tokens, cites the right code no more often and is worse at saying
  "not in this repo".
- No LangChain, no vector database; 72 Python + 9 JavaScript tests, a stress test and lint in CI.

## Results

[![Results on 100 SWE-bench Lite issues: hybrid search finds the fixed file in the top 5 for 79% of issues against 64% for BM25; the call graph adds nothing; the agent's claims are better grounded than one-shot RAG's, at 2.6× the cost](docs/results.png)](https://suryanshu24052006.github.io/Repolens-/#results)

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

- **Hybrid search is the best retriever:** a changed file in the top 5 for 79% of issues vs 64% for BM25, and
  47% vs 37% at rank 1.
- **The graph does not help ranking:** 0 wins / 2 losses at file level, 5 / 24 at function level. Issues describe
  symptoms, so a hit's callers and callees are rarely where the fix lands; the graph stays as an agent tool.
- **Hardest cases:** django and sympy (62 of 100 issues, 75–79% R@5); function-level localization is about half
  solved (49% R@10).

**Answering benchmark: is the agent worth it?** 45 hand-written questions over two repos (30 on finseek, 15 on
[pallets/itsdangerous](https://github.com/pallets/itsdangerous)), each with gold line ranges at a pinned commit; 3 are
deliberately unanswerable (the right answer is "not in this repo"). Both systems answer every question with
`qwen3.8-27b` on Groq; each answer must cite `file:line`, and a second model (`gpt-oss-20b`) judges every cited claim
against the lines it cites. Raw rows: [`results/answering_qwen.jsonl`](results/answering_qwen.jsonl).

| `qwen3.8-27b`, 45 questions | Citation hits gold | Claims supported by cited lines | "Not in this repo" correct | Tokens / answer | Seconds / answer |
| --- | --- | --- | --- | --- | --- |
| **One-shot RAG** (hybrid top 8, one call) | 93.3% | 40.0% | **3 of 3** | **2,487** | **18.6** |
| Agent (search / read / neighbors tools) | 95.6% | 51.3% | 1 of 3 | 6,442 | 49.0 |

Claim support is measured on the 42 answerable questions. Paired over them: +11.3 points for the agent (95% CI
[+2.3, +20.2], p = 0.019; 26 wins, 10 losses). Citation hit, over all 45: +2.2 points (p = 1.0).

**Scoring correction:** the first published version counted a "NOT FOUND" reply as 100% supported, so one-shot RAG got
full marks for wrongly refusing one question, and correct refusals were counted twice. It reported 46% vs 51%
(p = 0.41). A wrong "NOT FOUND" now scores 0; without that question (`finseek-20`) the gap is +10.4 points (p = 0.030,
n = 41). The model answers are unchanged.

- **Better grounded, at a price:** the agent's claims hold up more often, but it takes 2.6× the tokens and time and
  does not cite the right code more often.
- **One-shot RAG says "I don't know" better:** 3 of 3 unanswerable questions vs 1 of 3 for the agent.
- **Limits:** one answering model, a small question set, and an LLM judge not yet checked against human labels.
- **A correct citation is not a correct claim:** about half of the agent's claims and 60% of one-shot RAG's fail the
  check, which is why every claim is verified. Four failure modes from the live run (malformed tool calls, rate limits,
  daily quotas) are fixed with regression tests.

### Stress test and sample-project check

[`scripts/stress_core.py`](scripts/stress_core.py) runs on every push, no LLM needed ([report](results/stress.md)):
1,000 queries including hostile input (5,000 characters, injection, path traversal, emoji) on 16 threads with
**0 errors**; 500 malformed agent tool calls with **0 crashes**; on a sample bank app with known answers, hybrid
search ranks the right function first for 7 of 8 questions. It also found a call-graph bug (calls on typed
parameters), now fixed with a regression test.

## How it works

[![Animated 3D diagram of how RepoLens works](docs/how-it-works-3d.webp)](https://suryanshu24052006.github.io/Suryanshu24052006/#repolens)

<sub>Click the diagram to rotate it in 3D.</sub>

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

- **Chunks:** `ast` splits files into functions, methods and class headers with exact line ranges.
- **Graph:** import, call and defined-in edges; calls resolve via imports, then `self.method`, then the same module.
- **Search:** BM25 on split identifiers (`applyTax` → `apply tax`) + normalised embeddings, fused with RRF.
- **Agent:** at most 6 tool steps, must cite every sentence or reply `NOT FOUND`; each sentence is then judged
  supported, unsupported, uncited or invalid (cites lines that don't exist).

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

`--no-dense` skips the embedding model. The localization run resumes after a crash and can shard across parallel
GitHub Actions jobs (**Actions → localization benchmark**).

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

graphify, code-graph-rag, claude-context and sage build code graphs or code search; none publishes a measured
graph-vs-plain comparison or checks citations claim by claim.
