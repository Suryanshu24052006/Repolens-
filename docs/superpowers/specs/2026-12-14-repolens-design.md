# RepoLens: design

Date: 2026-12-14. Status: approved in conversation (the design as proposed); items marked
*(builder's call)* were filled in afterwards and can be changed.

## Intent

A portfolio project that complements finseek. finseek shows retrieval work: it fine-tunes a
retriever and tests whether the gain is real. RepoLens shows the LLM side: an assistant that
plans its own searches over a codebase, answers with `file:line` citations, checks each claim
against the code it cites, and is measured with real numbers.

It is also a tool the author can use on their own repos.

## What the user meets

- `repolens index <path-or-git-url>` builds an index of a Python repo.
- `repolens ask "<question>"` from the terminal, or a Gradio chat page with the same features.
- Every answer is short. Each claim ends with a citation such as `src/finseek/mining.py:14-35`,
  and in the web UI a citation opens those exact lines.
- A collapsible trace shows what the agent did: the searches it ran, the files it read, and the
  imports or calls it followed.
- When a claim can't be supported by the code it cites, the claim is dropped or marked. When
  nothing relevant is found, the answer says "not found in this repo" instead of guessing.
- `repolens eval` reproduces every number in the README.
- A hosted demo (a Hugging Face Space) comes preloaded with a few well-known repos.

## Goals

1. Hybrid retrieval over code: keyword search (BM25, written from scratch as in finseek),
   embeddings, and expansion along the import and call graph.
2. An agentic answer loop: the LLM calls tools (`search`, `read`, `neighbors`) within a step
   budget, then writes a cited answer.
3. Claim verification: each sentence of the answer is checked against the lines it cites.
4. Measured results, with significance tests, on two benchmarks:
   - **Localization** on SWE-bench Lite. Each instance pairs a real GitHub issue with the patch
     that fixed it, so the files and functions in that patch are the ground truth. The question
     is: given the issue, does each retrieval system find the right files and functions?
   - **Answering** on a hand-written set of about 80 questions over 3 repos (finseek plus two
     well-known Python libraries). Each question has gold `file:line` ranges, and about 10% have
     no answer in the repo.
5. Comparison across 2–3 LLMs: accuracy, supported-claim rate, cost and latency per question.

## Non-goals (v1)

- Languages other than Python: parse with the standard library `ast`, not tree-sitter.
- Editing code or generating patches.
- An MCP server, IDE plugin or vector database. A NumPy matrix is enough at this scale, as in
  finseek.

## Anti-goals (a failure even if it works)

- Another "chat with your repo" wrapper with no numbers. Big tools already do that well
  (see prior art); the measurements are this project's reason to exist.
- A framework-heavy black box. Each retrieval step must be explainable in a few lines, as
  finseek's are, so no LangChain or LlamaIndex in the core.
- Claims about the graph or the agent "helping" without a significance test behind them.

## Prior art (GitHub search, 2026-12-14)

| Repo | What it does | How RepoLens differs |
| --- | --- | --- |
| Graphify-Labs/graphify (~160k stars) | Turns a codebase into a queryable knowledge graph | A product, not an experiment; publishes no localization benchmark |
| vitali87/code-graph-rag (~5.5k) | Graph-based RAG for monorepos, can edit code | No measured comparison of graph vs. plain retrieval |
| zilliztech/claude-context (~12.8k) | Code-search MCP for coding agents | Retrieval only; no cited answers or claim checks |
| Storia-AI/sage (~1.3k, inactive since 2024) | Chat with any codebase | No evaluation |
| Many small "codebase-qa-agent" repos | LangGraph + RAG demos | Rarely measured; one reports a RAG-vs-no-context baseline |
| AntoineToussaint/codeloc-bench, sakshamg251206/patchscope-cf | File localization with SWE-bench gold patches | Close to the localization eval; RepoLens adds the answering side and claim checks |

Positioning: **"Does a code graph actually help an LLM answer questions about a repo, and by
how much?"**, with the answer shown in a results table and a working tool behind it.

## Approaches considered

1. **Plain hybrid RAG**: BM25 plus embeddings plus a single LLM call. Simple and cheap, but it
   cannot follow code across files, and it is what every other demo already does.
2. **Graph + agentic retrieval (chosen)**: hybrid search, then an LLM that can follow imports and
   calls with tools. It answers questions that span several files, and it makes the graph's
   contribution something we can measure, which is the project's point. It costs more tokens per
   question, which the eval reports.
3. **Long context**: put the whole repo in a 1M-token window. Works for small repos and is a
   useful baseline, but it doesn't scale and shows no retrieval skill. It is included as a
   baseline system for small repos only *(builder's call)*.

## How it is built (decided)

- Python 3.10+, packaged like finseek: `src/repolens/`, `pyproject.toml`, pytest, GitHub Actions
  CI with no network calls in tests.
- **Chunking**: one chunk per function, method or class, plus a module-header chunk, each with
  exact line ranges, from `ast`.
- **Graph**: nodes are modules, classes and functions; edges are imports, calls resolved by
  name within the repo, and "defined in". Built with `ast`, stored as adjacency lists.
- **Retrieval**: BM25 on code tokens (identifiers split on camelCase and snake_case), plus a
  dense retriever, fused with RRF, then optional one-hop graph expansion.
- **LLM access**: any OpenAI-compatible endpoint, as in finseek, so local Ollama, Groq,
  OpenRouter and similar all work. Tool calling uses the standard `tools` field.
- **UI**: Gradio, deployable to a Hugging Face Space.

## Left to the builder

- Embedding model *(builder's call: start with a small general model such as
  `BAAI/bge-small-en-v1.5`, and try one code-specific model if time allows)*.
- SWE-bench sample size *(builder's call: about 100 SWE-bench Lite instances, with indexes
  cached per repo and commit; report which instances were used)*.
- Claim verification method *(builder's call: an LLM judge given the claim plus the cited
  lines, outputting supported / not supported; spot-check about 50 judgements by hand and report
  agreement)*.
- Exact metrics: file Recall@1/5/10, function Recall@10 and MRR for localization; citation hit
  rate, supported-claim rate, correct "not found" rate, and cost and latency for answering.
