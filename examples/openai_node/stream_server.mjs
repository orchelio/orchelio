// A Node app that streams the daemon's answer to a browser.
//
//   node stream_server.mjs            # then open http://127.0.0.1:8788
//
// No dependencies: the daemon speaks OpenAI's wire format, so `fetch` is enough. What a web app has to
// do is in three places below — forward the stream, keep the one plan-source header, and read the usage
// of the final chunk. The reserved model id is `orchelio` (or `orchelio:fast`, `orchelio:quality`, ...);
// `priority` is an extra body field the router reads and other OpenAI servers ignore.
import { createServer } from "node:http";

const DAEMON = process.env.ORCHELIO_BASE_URL ?? "http://127.0.0.1:8765/v1";
const DAEMON_KEY = process.env.ORCHELIO_DAEMON_API_KEY ?? "local"; // any string on loopback
const PORT = Number(process.env.PORT ?? 8788);

const PAGE = `<!doctype html><meta charset="utf-8"><title>Orchelio streaming demo</title>
<style>body{font:14px system-ui;margin:2rem;max-width:44rem}textarea{width:100%;height:4rem}
#meta{color:#555;margin:.5rem 0}#out{white-space:pre-wrap;border:1px solid #ddd;padding:1rem;min-height:6rem}</style>
<h1>Orchelio streaming demo</h1>
<textarea id="q">Explain photosynthesis in two sentences.</textarea>
<p><label>priority <select id="p">
<option value="orchelio:balanced">balanced</option><option value="orchelio:quality">quality</option>
<option value="orchelio:fast">fast</option><option value="orchelio:frugal">frugal</option></select></label>
<button id="go">Ask</button></p>
<div id="meta"></div><div id="out"></div>
<script>
const out = document.getElementById("out"), meta = document.getElementById("meta");
document.getElementById("go").onclick = () => {
  out.textContent = ""; meta.textContent = "…";
  const url = "/ask?model=" + encodeURIComponent(document.getElementById("p").value) +
              "&q=" + encodeURIComponent(document.getElementById("q").value);
  const es = new EventSource(url);
  let t0 = performance.now(), first = null, chunks = 0;
  es.addEventListener("meta", (e) => {
    const m = JSON.parse(e.data);
    meta.textContent = "answered by " + m.model + " · plan source " + m.plan_source + " · request " + m.request_id;
  });
  es.addEventListener("delta", (e) => {
    if (first === null) first = Math.round(performance.now() - t0);
    chunks++; out.textContent += JSON.parse(e.data).text;
  });
  es.addEventListener("usage", (e) => {
    const u = JSON.parse(e.data);
    meta.textContent += " · " + chunks + " chunks, first in " + first + " ms, " +
                        (u ? u.completion_tokens + " output tokens" : "no usage");
  });
  es.addEventListener("done", () => es.close());
  es.onerror = () => { meta.textContent += " · stream error"; es.close(); };
};
</script>`;

const send = (res, event, data) => res.write(`event: ${event}\ndata: ${JSON.stringify(data)}\n\n`);

async function ask(url, res) {
  const q = url.searchParams.get("q") ?? "";
  const model = url.searchParams.get("model") ?? "orchelio";
  res.writeHead(200, { "content-type": "text/event-stream", "cache-control": "no-cache",
                       connection: "keep-alive" });
  const upstream = await fetch(`${DAEMON}/chat/completions`, {
    method: "POST",
    headers: { "content-type": "application/json", authorization: `Bearer ${DAEMON_KEY}` },
    body: JSON.stringify({ model, messages: [{ role: "user", content: q }], stream: true,
                           stream_options: { include_usage: true } }),
  });
  if (!upstream.ok) {
    send(res, "meta", { model: "-", plan_source: `HTTP ${upstream.status}`, request_id: "-" });
    send(res, "delta", { text: await upstream.text() });
    send(res, "done", {});
    return res.end();
  }
  // (1) the one header a UI wants: where the decision came from (cloud / cache / static / default)
  const planSource = upstream.headers.get("x-orchelio-plan-source") ?? "?";
  const requestId = upstream.headers.get("x-request-id") ?? "?";
  let announced = false, usage = null;
  let buffer = "";
  for await (const piece of upstream.body) {
    buffer += Buffer.from(piece).toString("utf8");
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";                     // an SSE frame can be split across reads
    for (const line of lines) {
      if (!line.startsWith("data:")) continue;
      const payload = line.slice(5).trim();
      if (payload === "[DONE]") continue;
      const chunk = JSON.parse(payload);
      if (!announced) {                             // (2) the model that actually answers
        send(res, "meta", { model: chunk.model, plan_source: planSource, request_id: requestId });
        announced = true;
      }
      const text = chunk.choices?.[0]?.delta?.content;
      if (text) send(res, "delta", { text });
      if (chunk.usage) usage = chunk.usage;         // (3) the final chunk carries the token counts
    }
  }
  send(res, "usage", usage);
  send(res, "done", {});
  res.end();
}

createServer(async (req, res) => {
  const url = new URL(req.url ?? "/", `http://${req.headers.host}`);
  if (url.pathname === "/ask") {
    try {
      await ask(url, res);
    } catch (e) {
      send(res, "meta", { model: "-", plan_source: `error: ${e.message}`, request_id: "-" });
      send(res, "done", {});
      res.end();
    }
    return;
  }
  res.writeHead(200, { "content-type": "text/html; charset=utf-8" }).end(PAGE);
}).listen(PORT, "127.0.0.1", () =>
  console.log(`streaming demo on http://127.0.0.1:${PORT}  (daemon ${DAEMON})`));
