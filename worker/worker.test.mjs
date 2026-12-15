// Unit tests for the Groq proxy Worker. Run: node --test worker/worker.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import worker from "./worker.js";

const SITE = "https://suryanshu24052006.github.io";
const env = { GROQ_API_KEY: "test-key" };

function req(body, { origin = SITE, method = "POST" } = {}) {
  return new Request("https://proxy.example/chat", {
    method, headers: { "content-type": "application/json", origin },
    body: method === "POST" ? JSON.stringify(body) : undefined,
  });
}

function withUpstream(fn) {
  const calls = [];
  const real = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    calls.push({ url, init, body: JSON.parse(init.body) });
    return new Response(JSON.stringify({ choices: [{ message: { content: "ok" } }] }), { status: 200 });
  };
  return fn(calls).finally(() => { globalThis.fetch = real; });
}

const ok = { model: "qwen/qwen3.8-27b", messages: [{ role: "user", content: "hi" }] };

test("forwards an allowed request with the secret key and CORS for the site", () => withUpstream(async (calls) => {
  const r = await worker.fetch(req(ok), env);
  assert.equal(r.status, 200);
  assert.equal(r.headers.get("access-control-allow-origin"), SITE);
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, "https://api.groq.com/openai/v1/chat/completions");
  assert.equal(calls[0].init.headers.authorization, "Bearer test-key");
  assert.ok(calls[0].body.max_tokens <= 1024);
}));

test("rejects other origins, unknown models, oversized bodies and non-POST", () => withUpstream(async (calls) => {
  assert.equal((await worker.fetch(req(ok, { origin: "https://evil.example" }), env)).status, 403);
  assert.equal((await worker.fetch(req({ ...ok, model: "some/expensive-model" }), env)).status, 400);
  const big = { ...ok, messages: [{ role: "user", content: "x".repeat(70000) }] };
  assert.equal((await worker.fetch(req(big), env)).status, 413);
  assert.equal((await worker.fetch(req(null, { method: "GET" }), env)).status, 405);
  assert.equal(calls.length, 0);
}));

test("answers the CORS preflight and allows local testing", () => withUpstream(async () => {
  const pre = await worker.fetch(new Request("https://proxy.example/chat", {
    method: "OPTIONS", headers: { origin: "http://127.0.0.1:8765" } }), env);
  assert.equal(pre.status, 204);
  assert.equal(pre.headers.get("access-control-allow-origin"), "http://127.0.0.1:8765");
}));
