# RepoLens: does a code graph actually help an LLM answer questions about a repo?

![tests](https://github.com/Suryanshu24052006/repolens/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

**In 30 seconds**
- Ask a question about any Python repo; the answer cites `file:line` for every claim, and each
  claim is checked against the lines it cites by a second LLM call.
- The LLM works as an agent with three tools: `search` (BM25 + embeddings, fused with RRF),
  `read` (exact numbered lines) and `neighbors` (the import and call graph, built with `ast`).
- Two benchmarks measure whether the graph and the agent are worth their cost, with paired
  significance tests: **localization** on SWE-bench Lite (does it find the code a real fix
  changed?) and **answering** on hand-written questions with gold line ranges.
- No LangChain, no vector database: every retrieval step is a few readable lines.

Plenty of tools let you "chat with your repo". Very few publish numbers. RepoLens is built around
the question an engineering team would ask before adopting one: **is graph-aware, agentic
retrieval better than plain RAG, by how much, and is the difference real?**

## Results

> **Status:** code complete and tested (CI green); the first full benchmark run is pending.

**Localization** (SWE-bench Lite, 100 issues; gold = files and functions the merged fix changed):

| System | File R@1 | File R@5 | File R@10 | Function R@10 | Function MRR@10 |
| --- | --- | --- | --- | --- | --- |
| BM25 | | | | | |
| Dense (bge-small) | | | | | |
| Hybrid (RRF) | | | | | |
| Hybrid + graph | | | | | |
| Agent | | | | | |

**Answering** (hand-written questions with gold `file:line` ranges; 10% have no answer in the repo):

| Model | System | Citation hit | Supported claims | Correct NOT FOUND | Tokens | Cost |
| --- | --- | --- | --- | --- | --- | --- |
| | Plain RAG (one call) | | | | | |
| | Agent + graph | | | | | |
| | Whole repo in context | | | | | |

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
product over normalised embeddings, and RRF fuses the two rankings. `hybrid+graph` keeps the top
half of the hybrid hits and gives the other half to their call and import neighbours.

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
               evals/        SWE-bench localization, answering benchmark
app.py         Gradio demo
data/          questions.jsonl (gold file:line ranges, pinned commits)
tests/         offline unit tests with a tiny fixture repo and a scripted LLM
```

## Limitations

- Python only (by design for v1).
- Call resolution is by name; dynamic dispatch, decorators that wrap calls and `getattr` are missed.
- A SWE-bench gold patch shows where one fix went, not every relevant location, so localization
  recall is a lower bound.
- The claim judge is itself an LLM; its agreement with hand checks on 50 verdicts will be reported
  with the results.
- The question set currently covers finseek only (30 questions); requests and click are next.

## Prior art

| Project | What it does | How RepoLens differs |
| --- | --- | --- |
| Graphify-Labs/graphify | Codebase to queryable knowledge graph | Publishes no localization benchmark |
| vitali87/code-graph-rag | Graph RAG for monorepos | No measured graph-vs-plain comparison |
| zilliztech/claude-context | Code-search MCP for agents | Retrieval only, no checked citations |
| Storia-AI/sage | Chat with a codebase | No evaluation |
