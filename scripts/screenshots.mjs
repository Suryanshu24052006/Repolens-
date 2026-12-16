// Sharp README screenshots: headless Chrome at 2x pixel density (2560 px wide), PNG.
// Usage: node scripts/screenshots.mjs <site-url> [proxy-url]   (serve site/ first, e.g. python -m http.server)
import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [site = "http://127.0.0.1:8765/", proxy = ""] = process.argv.slice(2);
const CHROME = process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const port = 9333;
const chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${port}`, "--hide-scrollbars", "--no-first-run",
  `--user-data-dir=${mkdtempSync(join(tmpdir(), "shots-"))}`, "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let target;
for (let i = 0; i < 50 && !target; i++) {
  await sleep(200);
  try { target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find((t) => t.type === "page"); } catch {}
}
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => (ws.onopen = r));
let id = 0; const waiting = new Map();
ws.onmessage = (e) => { const m = JSON.parse(e.data); if (waiting.has(m.id)) { waiting.get(m.id)(m); waiting.delete(m.id); } };
const cdp = (method, params = {}) => new Promise((r) => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
const js = async (expr) => (await cdp("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;

async function shot(file, { scheme = "light", selector, pad = 24, setup = "", fromTop = false }) {
  await cdp("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: scheme }] });
  await cdp("Emulation.setDeviceMetricsOverride", { width: 1280, height: 800, deviceScaleFactor: 2, mobile: false });
  await cdp("Page.navigate", { url: site + (proxy ? `?proxy=${proxy}` : "") });
  await sleep(1500);
  await js(`document.querySelectorAll('.reveal').forEach(e => e.classList.add('in')); document.documentElement.style.scrollBehavior='auto'; 1`);
  if (setup) await js(setup);
  await sleep(1200);
  const box = await js(`(() => { const r = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect();
    return { x: r.left + scrollX, y: r.top + scrollY, w: r.width, h: r.height }; })()`);
  if (fromTop) { box.h += box.y; box.y = 0; box.x = 0; box.w = 1280; }
  const clip = { x: Math.max(0, box.x - pad), y: Math.max(0, box.y - pad), width: box.w + 2 * pad, height: box.h + 2 * pad, scale: 1 };
  const { result } = await cdp("Page.captureScreenshot", { format: "png", clip, captureBeyondViewport: true });
  writeFileSync(file, Buffer.from(result.data, "base64"));
  console.log(file, Math.round(clip.width * 2), "x", Math.round(clip.height * 2));
}

const search = (q, pick) => `(async () => { const i = document.getElementById('q'); i.value = ${JSON.stringify(q)};
  document.getElementById('qf').requestSubmit(); await new Promise(r => setTimeout(r, 1500));
  const want = ${JSON.stringify(pick)};
  [...document.querySelectorAll('#hits button')].find(e => e.textContent.includes(want))?.click(); return 1; })()`;
const which = process.env.SHOTS || "search,results";
if (which.includes("hero")) await shot("docs/hero.png", { selector: ".hero", pad: 0, fromTop: true });
if (which.includes("search")) await shot("docs/search.png", { selector: "#demo", pad: 0, setup: search("how is recall@k computed?", "recall_at_k") });
if (which.includes("results")) await shot("docs/results.png", { selector: "#results", pad: 0 });
if (which.includes("agent")) await shot("docs/agent.png", { selector: "#agent", setup: `(async () => {
  document.querySelectorAll('#achips .chip')[1].click();
  for (let t = 0; t < 120 && document.getElementById('ago').disabled; t++) await new Promise(r => setTimeout(r, 1000));
  document.querySelector('#aans .cite')?.click(); return 1; })()` });
ws.close(); chrome.kill();
