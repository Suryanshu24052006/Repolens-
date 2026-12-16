// RepoLens agent in the browser: the same loop, prompts, tools and claim checks as src/repolens/agent.py and
// verify.py, over the exported index in data/<repo>.json. Search here is BM25 only (no embedding model in the page).

export const SYSTEM = `You answer questions about one Python code repository, using only code you have looked at.
Tools: search(query) finds relevant functions and classes; read(path, start, end) shows numbered lines;
neighbors(chunk_id) lists what a function calls, what calls it, and what a module imports.
Search first, read the code you rely on, and follow neighbors when the answer spans several files.
Answer in at most 6 sentences. End every factual sentence with a citation in exactly this form:
\`path/to/file.py:START-END\` (or \`path/to/file.py:LINE\`), using line numbers you have read.
If the repository does not contain the answer, reply with exactly: NOT FOUND`;
export const FORCE_FINAL = "Answer now using only what you have read.";
const JUDGE_SYSTEM = `You check whether a claim about source code is supported by the code shown.
Supported means the shown lines alone justify the claim. Reply with JSON only: {"supported": true} or {"supported": false}`;
const MAX_TOOL_CHARS = 4000;
const MAX_READ_LINES = 200;
const MAX_CLAIMS = 6; // free-tier quota: check at most this many claims per answer

export const TOOLS = [
  { type: "function", function: { name: "search", description: "Find the functions, methods and classes most relevant to a query.",
    parameters: { type: "object", properties: { query: { type: "string" } }, required: ["query"] } } },
  { type: "function", function: { name: "read", description: "Read numbered lines of a file (at most 200 lines; start defaults to 1).",
    parameters: { type: "object", properties: { path: { type: "string" }, start: { type: "integer" }, end: { type: "integer" } },
      required: ["path"] } } },
  { type: "function", function: { name: "neighbors", description: "List calls, callers, imports and the enclosing class of a chunk id.",
    parameters: { type: "object", properties: { chunk_id: { type: "string" } }, required: ["chunk_id"] } } },
];

const IDENT = /[A-Za-z_][A-Za-z0-9_]*/g;
const CAMEL = /[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+/g;
export function tokens(text) {
  const out = [];
  for (const id of text.match(IDENT) || []) {
    const parts = id.split("_").flatMap((p) => p.match(CAMEL) || []).map((p) => p.toLowerCase());
    if (parts.length > 1) out.push(id.toLowerCase());
    out.push(...(parts.length ? parts : [id.toLowerCase()]));
  }
  return out;
}

export function search(data, query, k = 8) {
  const scores = new Map();
  for (const t of new Set(tokens(query))) for (const [i, w] of data.postings[t] || []) scores.set(i, (scores.get(i) || 0) + w);
  return [...scores].filter(([, s]) => s > 0).sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, k).map(([i]) => i);
}

const loc = (c) => `[${c.id}] ${c.path}:${c.start}-${c.end} (${c.kind})`;

export function readLines(data, path, start, end) {
  const lines = data.files[path];
  if (!lines || start < 1 || start > lines.length || end < start) return null;
  end = Math.min(end, lines.length, start + MAX_READ_LINES - 1);
  const out = [];
  for (let n = start; n <= end; n++) out.push(`${n}: ${lines[n - 1]}`);
  return out.join("\n");
}

export function runTool(data, name, rawArgs) {
  let args;
  try {
    args = JSON.parse(rawArgs || "{}");
    if (!args || typeof args !== "object" || Array.isArray(args)) throw new Error("arguments must be a JSON object");
  } catch (e) { return `ERROR: invalid JSON arguments (${e.message})`; }
  if (name === "search") {
    if (typeof args.query !== "string") return "ERROR: bad arguments for search (query)";
    const hits = search(data, args.query);
    if (!hits.length) return "No matches.";
    return hits.map((i) => {
      const c = data.chunks[i];
      const head = c.text.split("\n").filter((l) => l.trim()).slice(0, 3);
      return `${loc(c)} via bm25\n    ${head.join("\n    ")}`;
    }).join("\n");
  }
  if (name === "read") {
    if (typeof args.path !== "string") return "ERROR: bad arguments for read (path)";
    const start = parseInt(args.start, 10) || 1;
    const end = parseInt(args.end, 10) || start + MAX_READ_LINES - 1;
    const text = readLines(data, args.path, start, end);
    return text === null ? `ERROR: no such file or line range: ${args.path}:${start}-${end}` : `${args.path}\n${text}`;
  }
  if (name === "neighbors") {
    const i = data.chunks.findIndex((c) => c.id === String(args.chunk_id));
    if (i < 0) return `ERROR: unknown chunk id '${args.chunk_id}'; use an id shown in [brackets] by search`;
    return data.graph[i].map(([j, rel]) => `${rel}: ${loc(data.chunks[j])}`).join("\n") || "No neighbors.";
  }
  return `ERROR: unknown tool '${name}'; use search, read or neighbors`;
}

const CITATION = /`?((?:[\w.-]+\/)*[\w.-]+\.py):(\d+)(?:-(\d+))?`?/g;
export function parseCitations(text) {
  const out = [];
  for (const m of text.matchAll(CITATION)) {
    const a = +m[2], b = m[3] ? +m[3] : a;
    const c = { path: m[1].replace(/^\.\//, ""), start: Math.min(a, b), end: Math.max(a, b) };
    if (!out.some((o) => o.path === c.path && o.start === c.start && o.end === c.end)) out.push(c);
  }
  return out;
}

export const isNotFound = (text) => text.trim().replace(/\.$/, "").toUpperCase() === "NOT FOUND";

export async function runAgent(question, data, chat, { maxSteps = 6, onStep = () => {} } = {}) {
  const messages = [{ role: "system", content: SYSTEM }, { role: "user", content: question }];
  const trace = [];
  const used = { prompt: 0, completion: 0 };
  const call = async (tools) => {
    const r = await chat(messages, tools);
    used.prompt += r.promptTokens || 0;
    used.completion += r.completionTokens || 0;
    return r;
  };
  let final = null;
  for (let step = 0; step < maxSteps && final === null; step++) {
    const r = await call(TOOLS);
    if (!r.toolCalls.length) { final = r.content || ""; break; }
    messages.push({ role: "assistant", content: r.content, tool_calls: r.toolCalls.map((c) =>
      ({ id: c.id, type: "function", function: { name: c.name, arguments: c.arguments } })) });
    for (const c of r.toolCalls) {
      const result = runTool(data, c.name, c.arguments).slice(0, MAX_TOOL_CHARS);
      let args = {};
      try { args = JSON.parse(c.arguments || "{}"); } catch { /* shown as raw text */ }
      const s = { tool: c.name, arguments: args, preview: result.slice(0, 300),
        hits: result.split("\n").filter((l) => l.startsWith("[")).length };
      trace.push(s);
      onStep(s);
      messages.push({ role: "tool", tool_call_id: c.id, content: result });
    }
  }
  if (final === null) {
    // Plain-text evidence: strict providers reject a no-tools request whose history holds tool calls.
    const evidence = messages.filter((m) => m.role === "tool").map((m) => m.content).join("\n\n");
    messages.splice(2, messages.length,
      { role: "user", content: `Evidence from the repository:\n\n${evidence}\n\n${FORCE_FINAL}` });
    final = (await call(null)).content || "";
  }
  final = final.trim();
  return { question, text: final, citations: parseCitations(final), trace, found: !isNotFound(final),
    promptTokens: used.prompt, completionTokens: used.completion };
}

export function splitClaims(text) {
  return text.split(/(?<=[.!?])\s+|\n+/).map((s) => s.trim()).filter(Boolean)
    .map((sentence) => ({ sentence, citations: parseCitations(sentence) }));
}

const validRange = (data, c) => { const l = data.files[c.path]; return !!l && 1 <= c.start && c.start <= c.end && c.end <= l.length; };

export async function verify(answer, data, judgeChat) {
  if (!answer.found) return [];
  const verdicts = [];
  let judged = 0;
  for (const claim of splitClaims(answer.text)) {
    if (!claim.citations.length) { verdicts.push({ claim, status: "no_citation" }); continue; }
    if (!claim.citations.every((c) => validRange(data, c))) { verdicts.push({ claim, status: "invalid_citation" }); continue; }
    if (judged >= MAX_CLAIMS) { verdicts.push({ claim, status: "unknown" }); continue; }
    judged++;
    const evidence = claim.citations.map((c) => `${c.path}\n${readLines(data, c.path, c.start, c.end)}`).join("\n\n");
    const r = await judgeChat([{ role: "system", content: JUDGE_SYSTEM },
      { role: "user", content: `Claim: ${claim.sentence}\n\nCode:\n${evidence}` }], null);
    const m = (r.content || "").match(/\{[\s\S]*?\}/);
    let value = null;
    try { value = m ? JSON.parse(m[0]).supported : null; } catch { value = null; }
    verdicts.push({ claim, status: value === true ? "supported" : value === false ? "unsupported" : "unknown" });
  }
  return verdicts;
}

// Chat over the proxy (OpenAI-compatible). Throws Error with a short message on failure.
export function proxyChat(url, model) {
  return async function chat(messages, tools) {
    const send = async (msgs) => fetch(url, { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify(tools ? { model, messages: msgs, tools } : { model, messages: msgs }) });
    let r, body;
    for (let attempt = 0; ; attempt++) {
      r = await send(messages);
      body = await r.text();
      const perDay = /per day|\(RPD\)|\(TPD\)/i.test(body);
      if (r.status !== 429 || perDay || attempt >= 4) break;
      // Per-minute limit: wait as asked (capped), then retry.
      const m = body.match(/try again in ([\d.]+)(ms|s)/);
      const wait = m ? (m[2] === "ms" ? +m[1] : +m[1] * 1000) : 2000;
      await new Promise((res) => setTimeout(res, Math.min(wait + 250, 20000)));
    }
    // A strict provider rejects a malformed tool call with a 400: tell the model what was wrong and let it retry.
    for (let fix = 0; !r.ok && tools && fix < 3 && /tool call validation failed|Parsing failed|failed_generation/.test(body); fix++) {
      r = await send([...messages, { role: "user", content: "Your last reply was rejected: " + body.slice(0, 300) +
        "\nCall a tool with all required arguments as valid JSON, or answer in plain text." }]);
      body = await r.text();
    }
    if (!r.ok && !tools && body.includes("called a tool")) {
      // Some models emit a tool call even when none are offered; ask once more for plain text.
      r = await send([...messages, { role: "user", content: "No tools are available. Reply in plain text." }]);
      body = await r.text();
    }
    if (!r.ok) {
      const quota = r.status === 429 && /per day|\(RPD\)|\(TPD\)/i.test(body);
      const err = new Error(quota ? "The free daily quota for the live agent is used up." : r.status === 429 ? "The model is busy; try again in a minute." : `LLM error ${r.status}`);
      err.quota = quota;
      throw err;
    }
    const j = JSON.parse(body);
    const msg = j.choices[0].message;
    return { content: msg.content, toolCalls: (msg.tool_calls || []).map((c) =>
      ({ id: c.id, name: c.function.name, arguments: c.function.arguments || "{}" })),
      promptTokens: j.usage?.prompt_tokens || 0, completionTokens: j.usage?.completion_tokens || 0 };
  };
}
