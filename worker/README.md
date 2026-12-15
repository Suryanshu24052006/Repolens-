# Live-agent proxy (Cloudflare Worker)

The website's live agent runs in the visitor's browser and sends its model calls through this Worker, which adds the
Groq key. The key never reaches the browser. The Worker only accepts requests from the project website (and
localhost), only for three models, with request size and output length capped.

## Deploy (free, about 5 minutes, no command line)

1. Sign up at https://dash.cloudflare.com (free plan).
2. **Workers & Pages -> Create -> Create Worker** (start from "Hello World"), name it `repolens-agent`, **Deploy**.
3. **Edit code**, replace everything with the contents of `worker.js`, **Deploy**.
4. **Settings -> Variables and Secrets -> Add**: type **Secret**, name `GROQ_API_KEY`, value = your Groq key. Save.
5. Copy the Worker's URL, e.g. `https://repolens-agent.<your-subdomain>.workers.dev`.

Tests: `node --test worker/worker.test.mjs`.
