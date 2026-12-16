// Tests for the in-browser agent. Run: node --test site/agent.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { parseCitations, proxyChat, runAgent, runTool, splitClaims, verify } from "./agent.js";

const data = JSON.parse(readFileSync(new URL("./data/finseek.json", import.meta.url), "utf8"));

function scripted(replies) {
  const calls = [];
  const chat = async (messages, tools) => {
    calls.push({ messages: structuredClone(messages), tools });
    const r = replies.shift();
    if (!r) throw new Error("scripted chat ran out of replies");
    return { content: r.content ?? null, toolCalls: r.toolCalls ?? [], promptTokens: 10, completionTokens: 5 };
  };
  return { chat, calls };
}

test("tools match the Python agent's formats", () => {
  const s = runTool(data, "search", '{"query": "hard negatives mining"}');
  assert.match(s, /^\[src\/finseek\/mining\.py::[^\]]+\] src\/finseek\/mining\.py:\d+-\d+ \(\w+\) via bm25/m);
  const r = runTool(data, "read", '{"path": "src/finseek/mining.py", "start": 3, "end": 4}');
  assert.equal(r.split("\n")[0], "src/finseek/mining.py");
  assert.match(r.split("\n")[1], /^3: /);
  assert.match(runTool(data, "read", '{"path": "src/finseek/mining.py"}').split("\n")[1], /^1: /);
  assert.match(runTool(data, "read", '{"path": "nope.py", "start": 1, "end": 2}'), /^ERROR: no such file/);
  const id = data.chunks.find((c) => c.qualname === "mine_triples").id;
  assert.match(runTool(data, "neighbors", JSON.stringify({ chunk_id: id })), /^\w+: \[/);
  assert.match(runTool(data, "neighbors", '{"chunk_id": "x"}'), /^ERROR: unknown chunk id/);
  assert.match(runTool(data, "bogus", "{}"), /^ERROR: unknown tool/);
});

test("agent searches, reads, then answers with citations", async () => {
  const { chat, calls } = scripted([
    { toolCalls: [{ id: "a", name: "search", arguments: '{"query": "hard negatives"}' }] },
    { toolCalls: [{ id: "b", name: "read", arguments: '{"path": "src/finseek/mining.py", "start": 1, "end": 5}' }] },
    { content: "Hard negatives skip the top BM25 hits (`src/finseek/mining.py:3-5`)." },
  ]);
  const steps = [];
  const a = await runAgent("Where are hard negatives mined?", data, chat, { onStep: (s) => steps.push(s.tool) });
  assert.equal(a.found, true);
  assert.deepEqual(a.citations, [{ path: "src/finseek/mining.py", start: 3, end: 5 }]);
  assert.deepEqual(steps, ["search", "read"]);
  assert.equal(calls[0].messages[0].role, "system");
  assert.ok(calls[0].tools.some((t) => t.function.name === "neighbors"));
});

test("forced final turn restates evidence without tool messages", async () => {
  const { chat, calls } = scripted([
    { toolCalls: [{ id: "a", name: "search", arguments: '{"query": "mining"}' }] },
    { toolCalls: [{ id: "b", name: "search", arguments: '{"query": "triples"}' }] },
    { content: "NOT FOUND" },
  ]);
  const a = await runAgent("q", data, chat, { maxSteps: 2 });
  const last = calls.at(-1);
  assert.equal(last.tools, null);
  assert.ok(last.messages.every((m) => m.role !== "tool" && !m.tool_calls));
  assert.match(last.messages.at(-1).content, /Evidence from the repository/);
  assert.equal(a.found, false);
});

test("claims are split and checked against the cited lines", async () => {
  assert.deepEqual(parseCitations("see `a/b.py:3-5` and c.py:7"),
    [{ path: "a/b.py", start: 3, end: 5 }, { path: "c.py", start: 7, end: 7 }]);
  assert.equal(splitClaims("One (`x.py:1`). Two.\nThree.").length, 3);
  const { chat, calls } = scripted([{ content: '{"supported": true}' }]);
  const text = "It skips top hits (`src/finseek/mining.py:3-5`). No citation here. Bad (`nope.py:1`).";
  const v = await verify({ found: true, text }, data, chat);
  assert.deepEqual(v.map((x) => x.status), ["supported", "no_citation", "invalid_citation"]);
  assert.equal(calls.length, 1);
  assert.match(calls[0].messages[1].content, /3: /);
});

test("proxy chat waits out per-minute limits but stops on the daily quota", async () => {
  const { proxyChat } = await import("./agent.js");
  const real = globalThis.fetch;
  const replies = [
    new Response('{"error":{"message":"Rate limit reached on tokens per minute (TPM). Please try again in 0.01s."}}', { status: 429 }),
    new Response(JSON.stringify({ choices: [{ message: { content: "ok" } }], usage: { prompt_tokens: 1, completion_tokens: 1 } })),
    new Response('{"error":{"message":"Rate limit reached on requests per day (RPD)"}}', { status: 429 }),
  ];
  let n = 0;
  globalThis.fetch = async () => { n++; return replies.shift(); };
  try {
    const chat = proxyChat("https://proxy.example", "m");
    assert.equal((await chat([{ role: "user", content: "hi" }], null)).content, "ok");
    assert.equal(n, 2);
    await assert.rejects(chat([{ role: "user", content: "hi" }], null), (e) => e.quota === true);
  } finally { globalThis.fetch = real; }
});

test("proxy chat feeds a rejected tool call back to the model and retries", async () => {
  const bad = { status: 400, body: '{"error":{"message":"tool call validation failed: parameters for tool search did not match schema: errors: [missing properties: \'query\']"}}' };
  const good = { status: 200, body: JSON.stringify({ choices: [{ message: { content: null, tool_calls: [{ id: "1", function: { name: "search", arguments: '{"query":"x"}' } }] } }] }) };
  const replies = [bad, good]; const sent = [];
  globalThis.fetch = async (_u, o) => { sent.push(JSON.parse(o.body)); const r = replies.shift(); return { ok: r.status === 200, status: r.status, text: async () => r.body }; };
  const out = await proxyChat("http://x", "m")([{ role: "user", content: "q" }], [{ type: "function" }]);
  assert.equal(out.toolCalls[0].arguments, '{"query":"x"}');
  assert.equal(sent.length, 2);
  assert.match(sent[1].messages.at(-1).content, /missing properties/);
});
