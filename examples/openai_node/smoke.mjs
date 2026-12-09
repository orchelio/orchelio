// OpenAI Node SDK against the Orchelio daemon: the JS counterpart of scripts/smoke_ollama.py.
// Verified on hardware (openai 7.25, Node 22): 11/11.
//
//   mkdir orchelio-node && cd orchelio-node && npm init -y && npm install openai
//   node smoke.mjs                       # daemon on http://127.0.0.1:8765
//
// Points that differ from the Python SDK: `.withResponse()` gives the raw response (headers X-Request-Id /
// X-Orchelio-Plan-Source); the daemon's `priority` is an extra body field (plain JS sends it as is; in
// TypeScript put `// @ts-expect-error router extension` above it); a stream is an async iterable.
import OpenAI from "openai";

const BASE = process.env.ORCHELIO_BASE_URL ?? "http://127.0.0.1:8765/v1";
// api_key: any string on loopback; the Daemon API Key when the daemon listens beyond loopback
const client = new OpenAI({ baseURL: BASE, apiKey: process.env.ORCHELIO_DAEMON_API_KEY ?? "local" });

const results = [];
const check = (name, ok, info = "") => {
  results.push(ok);
  console.log(`[${ok ? "OK " : "NG "}] ${name}${info ? "  — " + info : ""}`);
};
const ms = (t0) => `${((performance.now() - t0) / 1000).toFixed(1)}s`;

try {
  // 1. models: the reserved id plus the installed Ollama models
  const ids = [];
  for await (const m of client.models.list()) ids.push(m.id);
  check("models.list has orchelio + installed models", ids.includes("orchelio") && ids.length > 1, `${ids.length} models`);

  // 2. non-stream chat with the daemon's `priority` extension
  let t0 = performance.now();
  const { data: r1, response: raw1 } = await client.chat.completions
    .create({
      model: "orchelio",
      messages: [{ role: "user", content: "What is the capital of France? One word." }],
      priority: { quality: 10, cost: 0, speed: 0 },
    })
    .withResponse();
  const rid = raw1.headers.get("x-request-id");
  const source = raw1.headers.get("x-orchelio-plan-source");
  check("chat q10c0s0", /paris/i.test(r1.choices[0].message.content ?? ""),
        `model=${r1.model} plan-source=${source} rid=${rid} ${ms(t0)}`);
  check("response.model is the model that answered (not 'orchelio')", r1.model && r1.model !== "orchelio", r1.model);
  check("X-Request-Id and X-Orchelio-Plan-Source headers present", !!rid && !!source);

  // 3. streaming: chunks arrive, the last one carries usage
  t0 = performance.now();
  let text = "", chunks = 0, sawUsage = false, streamModel = "";
  const stream = await client.chat.completions.create({
    model: "orchelio:fast",
    messages: [{ role: "user", content: "Say hello in one word." }],
    stream: true,
  });
  for await (const chunk of stream) {
    chunks += 1;
    streamModel = chunk.model || streamModel;
    text += chunk.choices?.[0]?.delta?.content ?? "";
    if (chunk.usage) sawUsage = true;
  }
  check("stream preset :fast", chunks > 1 && text.trim().length > 0, `model=${streamModel} chunks=${chunks} text='${text.trim().slice(0, 30)}' ${ms(t0)}`);
  check("stream: final chunk carries usage", sawUsage);

  // 4. pass-through: an installed Ollama model name goes straight through (Ollama's own defaults, thinking
  //    included, so a tiny max_tokens can leave `content` empty — the point here is the `model` field)
  t0 = performance.now();
  const r2 = await client.chat.completions.create({
    model: "qwen3:0.6b",
    messages: [{ role: "user", content: "Reply with the single word: pong" }],
    max_tokens: 5,
  });
  check("pass-through qwen3:0.6b", r2.model === "qwen3:0.6b", `text='${(r2.choices[0].message.content ?? "").trim().slice(0, 20)}' ${ms(t0)}`);

  // 5. max_tokens honoured (OpenAI field → Ollama num_predict)
  const r3 = await client.chat.completions.create({
    model: "orchelio:fast",
    messages: [{ role: "user", content: "Count from one to fifty in words." }],
    max_tokens: 4,
  });
  check("max_tokens honoured", (r3.usage?.completion_tokens ?? 99) <= 5, `completion_tokens=${r3.usage?.completion_tokens}`);

  // 6. errors come back as OpenAI-shaped errors the SDK understands
  try {
    await client.chat.completions.create({
      model: "orchelio", messages: [{ role: "user", content: "x" }], priority: { quality: 8, cost: 3, speed: 0 },
    });
    check("error invalid_priority", false, "no error raised");
  } catch (e) {
    check("error invalid_priority", e.status === 400 && /sum to 10/.test(e.message), `status=${e.status}`);
  }
  try {
    await client.chat.completions.create({ model: "no-such-model:1b", messages: [{ role: "user", content: "x" }] });
    check("error model_not_found", false, "no error raised");
  } catch (e) {
    check("error model_not_found", e.status === 404, `status=${e.status}`);
  }

  // 7. explain (a router endpoint outside the OpenAI surface: plain fetch)
  const ex = await (await fetch(`${BASE}/explain/${rid}`)).json();
  check("explain for the first request", typeof ex.summary === "string" && ex.summary.includes("Plan from"), ex.summary.slice(0, 90));
} catch (e) {
  check("unexpected failure", false, `${e.name}: ${e.message}`);
}

const okCount = results.filter(Boolean).length;
console.log(`\n${okCount}/${results.length} checks passed`);
process.exit(okCount === results.length ? 0 : 1);
