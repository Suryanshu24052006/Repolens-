// Cloudflare Worker: a narrow proxy from the RepoLens website to Groq's chat API.
// The Groq key lives only here, as the secret GROQ_API_KEY. The proxy accepts requests only from the
// project website (and localhost for testing), only for three models, with capped size and output.

const UPSTREAM = "https://api.groq.com/openai/v1/chat/completions";
const SITE = "https://suryanshu24052006.github.io";
const MODELS = new Set(["qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]);
const MAX_BODY_CHARS = 60000;
const MAX_TOKENS = 1024;

function allowedOrigin(origin) {
  if (origin === SITE) return origin;
  if (/^http:\/\/(127\.0\.0\.1|localhost)(:\d+)?$/.test(origin || "")) return origin;
  return null;
}

function reply(status, body, origin) {
  const headers = { "content-type": "application/json" };
  if (origin) Object.assign(headers, {
    "access-control-allow-origin": origin,
    "access-control-allow-methods": "POST, OPTIONS",
    "access-control-allow-headers": "content-type",
    "vary": "origin",
  });
  return new Response(body === null ? null : typeof body === "string" ? body : JSON.stringify(body), { status, headers });
}

export default {
  async fetch(request, env) {
    const origin = allowedOrigin(request.headers.get("origin"));
    if (request.method === "OPTIONS") return origin ? reply(204, null, origin) : reply(403, { error: "origin" }, null);
    if (request.method !== "POST") return reply(405, { error: "POST only" }, origin);
    if (!origin) return reply(403, { error: "This proxy only serves the RepoLens website." }, null);

    const text = await request.text();
    if (text.length > MAX_BODY_CHARS) return reply(413, { error: "Request too large." }, origin);
    let body;
    try { body = JSON.parse(text); } catch { return reply(400, { error: "Invalid JSON." }, origin); }
    if (!body || !MODELS.has(body.model) || !Array.isArray(body.messages)) {
      return reply(400, { error: "Unsupported model or request." }, origin);
    }

    const upstream = {
      model: body.model, messages: body.messages, temperature: 0,
      max_tokens: Math.min(Number(body.max_tokens) || MAX_TOKENS, MAX_TOKENS),
    };
    if (Array.isArray(body.tools)) upstream.tools = body.tools;

    const r = await fetch(UPSTREAM, {
      method: "POST",
      headers: { "content-type": "application/json", authorization: `Bearer ${env.GROQ_API_KEY}` },
      body: JSON.stringify(upstream),
    });
    return reply(r.status, await r.text(), origin);
  },
};
