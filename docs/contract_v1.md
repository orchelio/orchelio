# API contract v1 — Orchelio

This document is the source of truth for two agreements: the one between the **daemon** (the local
router that runs on your machine) and its clients (§0–§10), and the one between the daemon and the
**cloud** (§11). The types live in `packages/orchelio/src/orchelio/schemas/` (Pydantic v2). When this
document and the types disagree, this document is fixed first and the types follow.
`packages/orchelio/tests/test_contract_doc.py` checks mechanically that the examples and tables here
agree with the types.

The parts:

- **Daemon** — runs on the user's machine (`http://127.0.0.1:<port>/v1`, package `orchelio-daemon`).
- **Cloud** — operated by Orchelio (`https://api.orchelio.com/cloud/v1`): the measured tables and the
  selection, keys, usage. It never calls an LLM.
- **Web** — `https://orchelio.com` (sign-up, Cloud API Keys, usage).

## 0. Promises (compatibility and principles)

- Base URL: `http://127.0.0.1:<port>/v1` (the port is a setting). **No authentication by default**
  (the daemon listens on loopback only). Only when it is configured to listen beyond loopback does it
  require `Authorization: Bearer <Daemon API Key>`.
- During `v1`, existing fields, endpoints and error codes are not removed and do not change meaning.
  Additions happen.
- Unknown fields: an unknown field in a request is **refused** (`invalid_request`). The exception is
  `/v1/chat/completions`, which is OpenAI-compatible: a field the daemon does not use — one of
  OpenAI's that is not supported (for example `logit_bias`), or one a tool adds of its own — is
  **ignored**, so that existing tools keep working unchanged. Clients **ignore** unknown fields in a
  response.
- **The contract exposes only "the model actually used", "the recommended model and its runners-up",
  and "errors".** The kinds of plan inside the router (cascades, gates, …), expected values and
  structured rationale are not part of the contract. The explanation is offered as text by
  `GET /v1/explain/{id}`.
- Every response carries an `X-Request-Id` header. A request that sends `X-Request-Id` gets it back.
- Providers (`provider`): `ollama` / `openai` / `xai` / `google` / `anthropic`. Values are only ever
  added; an existing value does not change meaning. The validation rule for `provider`
  (`^[a-z][a-z0-9_-]*$`, at most 64 characters) lets new values through unchanged.

## 1. Endpoints

| Method / path | Purpose |
|:--|:--|
| `POST /v1/chat/completions` | **The main one.** OpenAI-compatible. `model="orchelio"` routes and executes; a real model name is passed straight through |
| `GET /v1/models` | OpenAI-compatible model list (`orchelio` + presets + the models you can use) |
| `POST /v1/route` | Returns the recommendation only (no execution): one `model` + `alternatives` |
| `GET /v1/explain/{request_id}` | What happened for that request, as text |
| `GET /version` | Versions of the product, the contract and the measured table (for operators; outside `/v1`) |
| `GET /healthz` | Liveness and the state of the connection to the backends (the local Ollama and the commercial providers that have a key) |
| `GET /v1/stats` | Usage, and the saving compared with "always the largest model" (the same content as `orchelio stats`, as JSON) |
| `GET /v1/status` | The live state of the running daemon: models excluded by the circuit breaker, loaded models, where plans came from since start, the last cloud error. `orchelio status` reads it from another process. **Outside the compatibility promise** (its content may change between versions) |

A response header the daemon adds: `X-Orchelio-Plan-Source` = `cloud` | `local` | `cache` | `static` |
`default` | `passthrough` (where the plan came from; §11.6). `passthrough` means the request named an LLM
directly in `model`, so no routing happened.

A second header appears only in one case: `X-Orchelio-Balance: empty`. The free AI Routing requests of
the period are used and the balance is empty, so this answer came from the model the account chose for
that case (the cheapest or the most expensive model the request may use; §11.6), not from AI Routing.
When the account chose to refuse such requests instead, the answer is 402 `payment_required` (§8).

## 2. Shared types

### ModelRef

```json
{"provider": "ollama", "model": "qwen3:8b"}
```

`model` is written exactly as the provider writes it. Uniqueness is the pair `(provider, model)`.

### Priority

```json
{"quality": 8, "cost": 2, "speed": 0}
```

All three are required, integers from 0 to 10, summing to exactly 10. Otherwise 400
`invalid_priority` (the message includes the values received and their sum).

What they mean for local models: **`cost` = compute** (GPU time ≈ electricity; on a shared GPU, how
much of everyone else's share a request takes) and **`speed` = how long this request waits**. While
one model runs on one machine the two give the same order; they part when a plan runs several models
(in parallel = fast but resource-hungry, in sequence = cheap but slow) or when a model has to be
reloaded (which affects only the wait). For commercial models `cost` is money.

Presets (used as aliases of `model`; §3):

| Alias | priority |
|:--|:--|
| `orchelio:quality` | 10 / 0 / 0 |
| `orchelio:balanced` | 4 / 3 / 3 (the built-in default) |
| `orchelio:fast` | 5 / 0 / 5 |
| `orchelio:frugal` | 5 / 5 / 0 |

### Message

`{"role": "system" | "user" | "assistant" | "tool", "content": "..."}`. v1 is text only.

## 3. `POST /v1/chat/completions` (OpenAI-compatible)

### Request

An OpenAI Chat Completions request as it is (`model`, `messages`, `stream`, `temperature`,
`max_tokens`, `stop`, `seed`, `tools`, …). Of OpenAI's fields, these affect generation: `temperature`,
`top_p`, `max_tokens` / `max_completion_tokens`, `stop`, `seed`, `presence_penalty`,
`frequency_penalty`. The others (`n`, `tools`, `response_format`, `logit_bias`, `user`, …) are accepted
and ignored (v1 gives one answer, text only, no tool calls).

A request whose model AI Routing chooses is generated with **the same decoding settings the model
was measured with**, so that the measured numbers hold at run time. The settings are per model (`decoding` in `models.json`),
because providers differ: some commercial APIs refuse `temperature`, and none of them can switch
thinking off — only its strength can be set (`reason_effort`).

| Provider | What Orchelio sends | What it does not send |
|:--|:--|:--|
| `ollama` | `temperature: 0`; `think: false` for thinking models | — |
| `openai` / `anthropic` | the thinking strength fixed at measurement (`reason_effort`) | `temperature` (the API refuses it) |
| `xai` / `google` | the same | `temperature` (not sent at measurement, so not sent at run time) |

The settings actually sent can be read in the text of `GET /v1/explain/{id}`.
A pass-through request (`model` is a real model name), and a request that a rule sends to a fixed
model, run with the same defaults as calling the provider directly (its own temperature, thinking
on). Only for these two is OpenAI's `reasoning_effort` passed on when the request carries it; where
AI Routing chooses, the strength fixed at measurement is used instead.
When `messages[].content` is in OpenAI's multi-part form, only the text parts are used.

The daemon's extensions are these three fields only (at the top level of the body; from the OpenAI
SDK, pass them in `extra_body`):

| Field | Type | Meaning |
|:--|:--|:--|
| `priority` | Priority | When omitted: (1) the value embedded in the `model` alias, then (2) the rules file (`rules.default_priority`), then (3) the built-in default quality 4 / cost 3 / speed 3 |
| `tests` | string[] | Visible tests for code (Python `assert` statements and the like). Only when present does the code cascade become a candidate |
| `target` | string[] (1–10) | Limits the candidates for this request to these model names. Combined with the configured allow / deny as "target ∩ allow − deny". Names you do not have are ignored; when none is left, 422 `no_candidates` |

How `model` is read:

| Value of `model` | Behaviour |
|:--|:--|
| `"orchelio"` | Route and execute |
| `"orchelio:q8c2s0"` | The same, with the priority embedded in the alias (quality 8 / cost 2 / speed 0). All of `q`, `c`, `s` are required and sum to 10 |
| `"orchelio:quality"` / `":balanced"` / `":fast"` / `":frugal"` | The same, with a preset (the table in §2) |
| A usable model name (for example `"qwen3:8b"`, `"claude-haiku-5-5"`) | No routing; passed straight to that model's provider (Ollama for a local model, the provider's API for a commercial one) |
| Anything else | 404 `model_not_found`. **A model that is in the table but whose provider has no key gets a message that says how to set the key** (`needs an API key for anthropic: run orchelio providers set anthropic`) — "not installed" alone would send the user looking for `ollama pull` |

### Response

An OpenAI Chat Completions response as it is. `model` holds **the model that actually produced the
answer** (it may differ from the request's `model`, as OpenAI's specification allows). When several
models ran internally, `usage` is the total. Streaming uses OpenAI's SSE form (`data: {...}` /
`data: [DONE]`).

```json
{
  "id": "chatcmpl-01J9X…",
  "object": "chat.completion",
  "created": 1789718400,
  "model": "qwen2.5-coder:3b",
  "choices": [{"index": 0, "finish_reason": "stop",
               "message": {"role": "assistant", "content": "def is_prime(n: int) -> bool:\n    ..."}}],
  "usage": {"prompt_tokens": 212, "completion_tokens": 96, "total_tokens": 308}
}
```

### Request example (OpenAI SDK)

```python
client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")
resp = client.chat.completions.create(
    model="orchelio",
    messages=[{"role": "user", "content": "Implement def is_prime(n: int) -> bool in Python."}],
    extra_body={"priority": {"quality": 8, "cost": 2, "speed": 0},
                "tests": ["assert is_prime(7)", "assert not is_prime(1)"]},
)
print(resp.model)   # the model actually used, for example "qwen2.5-coder:3b"
```

## 4. `GET /v1/models` (OpenAI-compatible)

```json
{"object": "list",
 "data": [{"id": "orchelio", "object": "model", "owned_by": "orchelio"},
          {"id": "orchelio:quality", "object": "model", "owned_by": "orchelio"},
          {"id": "orchelio:balanced", "object": "model", "owned_by": "orchelio"},
          {"id": "orchelio:fast", "object": "model", "owned_by": "orchelio"},
          {"id": "orchelio:frugal", "object": "model", "owned_by": "orchelio"},
          {"id": "qwen3:8b", "object": "model", "owned_by": "ollama"},
          {"id": "gemma3:4b", "object": "model", "owned_by": "ollama"}]}
```

`data` holds `orchelio`, the named presets (the four in §2; `owned_by` is `orchelio`), and **the
models you can use** — whether a model is a routing candidate is a separate matter; a model outside
the measured table is listed too, for pass-through. "Usable" means the models in your Ollama **plus
the commercial models whose provider has a key**. `owned_by` is **that model's provider** (`ollama` /
`openai` / `xai` / `google` / `anthropic`): uniqueness is the pair (provider, model name), so a single
value for everything could not tell them apart. **Models of a provider without a key are not listed**
(there is no point in listing what cannot be called). The presets are listed so that tools that only
have a model picker (Open WebUI and others) can choose a User Priority. The `<reserved>:q8c2s0` form
is not listed because there are too many of them.

## 5. `POST /v1/route`

### Request `RouteRequest`

| Field | Type | Required | Meaning |
|:--|:--|:--|:--|
| `messages` | Message[] (at least 1) | yes | The conversation. Its text is used for classification and format inference |
| `priority` | Priority | no | When omitted, the configured `default_priority`, otherwise 4 / 3 / 3 |
| `rules` | Rules | no | §7. When omitted, the rules of the rules file |
| `target` | string[] (1–10) | no | Limits the candidates for this request. Same meaning as in §3 |
| `max_alternatives` | int 0–10 | no (default 3) | Number of runners-up |

### Response `RouteResponse`

```json
{
  "request_id": "req_01J9X…",
  "model": {"provider": "ollama", "model": "gemma3:4b"},
  "alternatives": [{"provider": "ollama", "model": "qwen3:8b"}, {"provider": "ollama", "model": "qwen3:1.7b"}]
}
```

A call that reaches AI Routing counts as one AI Routing request, exactly like a chat request (the
free quota and the balance of §11.3 apply). A call that a rule settles does not.

- `model` is "if this request is to be served by one model, this one". Even when a compound plan is
  best inside the router, a single-model recommendation is returned here.
- `alternatives` are the runners-up in order of preference: for failover when the recommended model
  is unavailable, for comparison, and for explanation.

## 6. `GET /v1/explain/{request_id}`

```json
{
  "request_id": "req_01J9X…",
  "summary": "Classified as CODE / code. At priority 8/2/0 a sequential cascade (qwen2.5-coder:3b → gemma3:4b → qwen3:8b) is best. The first model passed 3/3 tests, so its answer was used. Took 4.1 s; qwen3:8b alone was estimated at 9.2 s.",
  "details": {}
}
```

- `summary` is text for a person to read (English in v1). It includes the daemon's own time
  (classification and selection, not execution), and how candidates were dropped by failover or by
  the health monitor.
- `details` is **outside the compatibility promise** (structured data for debugging; its shape may
  change between versions). Clients do not depend on it.
- How long records are kept is a setting (30 days by default). An expired or unknown id gives 404
  `request_not_found`.

## 7. Rules (the same structure as the rules file `routing_rules.yaml`; JSON in a request)

```yaml
models:                                 # optional: add models that are not in the measured table (your own estimate)
  - ref: {provider: ollama, model: my-finetune:latest}
    quality: 7                          # 1–10, used in place of a measurement. Not allowed for a measured model (error)
    context_window: 32000
  # A commercial API model can be declared too. Unlike a local model its cost is real money, so
  # `price` is required (USD per million tokens). The key is given with `orchelio providers set <provider>`.
  - ref: {provider: openai, model: gpt-x-new}
    quality: 9
    price: {input: 2.50, output: 10.00}
    context_window: 400000
  # For a provider that is not in the measured table, declare the request shape as well (`backend`:
  # responses | openai_compat | messages; openai_compat also needs `base_url`). For a provider that is
  # in the table these are inherited from its rows and need not be written.
  - ref: {provider: mistral, model: large-3}
    quality: 8
    price: {input: 2.00, output: 6.00}
    backend: openai_compat
    base_url: https://api.mistral.ai/v1

routes:                                 # static rules: evaluated top to bottom, the first match is used (no dynamic selection)
  - when: {category: CODE}              # the classifier's category (needs the classifier)
    use: {provider: ollama, model: qwen2.5-coder:3b}
  - when: {format: mc}                  # output format (decided by regular expressions; no classifier needed)
    use: {provider: ollama, model: gemma3:1b}
  - when: {regex: "(?i)translate|traduire"} # a regular expression on the last user message (no classifier needed)
    use: {provider: ollama, model: gemma3:4b}
  - when: {min_input_tokens: 4000}      # length of the input (no classifier needed)
    use: {provider: ollama, model: qwen3:8b}
  - when: {priority: {speed: {min: 5}}} # a condition on the priority
    use: dynamic                        # `use` may also be "dynamic" (leave only this case to dynamic selection)
fallback: dynamic                       # when no rule matches: "dynamic" (measured table + priority) | {provider, model} (fixed)

constraints:
  allow: ["ollama/qwen3:*", "ollama/gemma3:4b"]   # "provider/model"; a trailing * is a prefix match. Omitted = allow all
  deny: ["ollama/llama3.2:1b"]
default_priority: {quality: 6, cost: 2, speed: 2}
```

### Order of evaluation

1. `routes` are evaluated from the top. A rule matches when **all** conditions of its `when` hold
   (AND). When the matching `use` is a model, that settles it (the `allow` / `deny` constraints apply
   here too: a rule whose `use` names a denied model, or a model you cannot use, is skipped). If
   that model then fails at run time, the daemon fails over to the next candidates. When it is
   `use: dynamic`, go to 2.
2. When nothing matches, `fallback`. `dynamic` means dynamic routing: the candidates are the models
   you have ∩ (the measured table ∪ `models`), with `constraints` applied, and the priority decides
   among them. When a model is written, that settles it; a model written there that you cannot use
   gives 422 `no_candidates`.
3. When no candidate is left, 422 `no_candidates` (no silent escape to another model).

### Conditions of `when`

| Condition | Type | Meaning | Classifier |
|:--|:--|:--|:--|
| `category` | `MATH` \| `CODE` \| `SCIENCE` \| `NLP` \| `GENERAL` | The classifier's category | needed |
| `format` | `mc` \| `cls` \| `gen` \| `code` | Output format (multiple choice / classification / free text / code), decided by regular expressions on the final prompt | not needed |
| `regex` | string (a Python regular expression) | Applied with `search` to the text of the last `user` message | not needed |
| `min_input_tokens` / `max_input_tokens` | int | Range of the number of input tokens (inclusive) | not needed |
| `priority` | `{quality \| cost \| speed: {min?, max?}}` | Range of the request's priority (inclusive) | not needed |

- `when` has at least one condition. When no rule uses `category` and `fallback` is a model, the
  daemon works without loading the classifier (a lighter start).
- The rule that matched appears in the `explain` summary, for example "fixed to gemma3:1b by routes[1]
  (format: mc)".
- An `allow` / `deny` pattern is a prefix match on `provider/model` (`*` only at the end). `allow` is
  applied first, then `deny`.

## 8. Errors

```json
{"error": {"code": "invalid_priority", "message": "priority: Value error, priority must sum to 10 (got quality=8, cost=3, speed=0 -> 11)", "details": {}}}
```

| HTTP | `code` | When |
|:--|:--|:--|
| 400 | `invalid_request` | Wrong shape, unknown field (`POST /v1/route` only; §0), missing required field, malformed alias |
| 400 | `invalid_priority` | The Priority rules are broken |
| 401 | `unauthorized` | Listening beyond loopback, and the token is missing or wrong |
| 402 | `payment_required` | The free AI Routing requests of the period are used, the balance is empty, **and the account chose to refuse AI Routing requests in that case**. `details` carries `billing_url` (where to top up or change the choice) and `resets_at` (when the free requests come back). Only requests that reach AI Routing get it: a request that names a model, or that a rule sends to a fixed model, is answered as usual |
| 404 | `model_not_found` | `model` is neither `orchelio` nor a model you can use |
| 404 | `request_not_found` | The `explain` id does not exist or has expired |
| 422 | `no_candidates` | The constraints leave no candidate |
| 502 | `backend_unavailable` | **No model could produce an answer**: Ollama unreachable, a model failed to load, a commercial provider unreachable, its key invalid, or rate-limited — for **every** candidate. Also a pass-through request whose model failed (there is no other candidate to move to) |
| 500 | `internal` | Inside the daemon |

The OpenAI-compatible endpoints return this envelope too (the OpenAI SDK puts `error.message` into
its exception).

**There is no error code for rate limits.** When a commercial API answers 429, Orchelio **moves on to
the next candidate**, so the request succeeds and nothing happens to the user — that is what routing
is for, so it is not shown as an error. The model stays out of the candidates for as long as the
provider asked (the circuit breaker); that it is out, and for how much longer, is visible in
`orchelio status` and `GET /v1/status`. **Only when every candidate fails** does the request end in
502 `backend_unavailable`.

## 9. `GET /version`, `GET /healthz`

These two, for operators, sit at the root. `/v1` is the namespace of the OpenAI-compatible surface
(what tools append to the base URL), not the product's version, so the two endpoints tools never
touch are not placed under it. `version` = the product (package) version, `contract_version` =
compatibility of the API's shape, `pool_version` = the version of the measured table.

```json
{"version": "1.0.0", "contract_version": "1.0", "product": "Orchelio", "pool_version": "2026-09-16"}
```
```json
{"status": "ok", "backend": {"url": "http://127.0.0.1:11434", "reachable": true, "models": 6}}
```

## 10. Open points (that affect the contract)

- An extension of `/v1/route` that returns a compound plan (`plan`) — a later addition, if there is
  demand.
- The `provider` names of backends other than Ollama and the four commercial providers (vLLM, the
  llama.cpp server) are not decided.
- The fields of `GET /v1/stats` are not fixed yet.
- **§11 is an internal contract**: it is outside the compatibility promise of §0 (fields are not
  removed, meanings do not change), and moves together with the versions of the daemon and the SDK.

## 11. Daemon ↔ cloud (internal contract)

The examples in this section are not checked mechanically, so their fences carry no language.

### 11.1 Principles

- Base URL: `https://api.orchelio.com/cloud/v1` (setting `ORCHELIO_CLOUD_URL`; the `cloud` in the path
  is a fixed prefix that tells it apart from the daemon's `/v1`).
- Authentication: `Authorization: Bearer <Cloud API Key>`. The Cloud API Key is issued on the web and
  saved by the daemon with `orchelio login <key>` (the environment variable `ORCHELIO_CLOUD_API_KEY`
  works too). Without a key: 401 (the free requests need a key as well). It is a different thing from the
  Daemon API Key (§0, `ORCHELIO_DAEMON_API_KEY`, what a tool passes as its api_key).
- **The text is not sent.** What goes to the cloud for a decision is the fields of §11.2 only (the
  classifier's output, the format, the length, the priority, the candidates, what is loaded, speeds).
  Besides that, the daemon reports counts: the uses of cached decisions (§11.8) and usage statistics
  (§11.10, which can be switched off). Neither contains text.
- **The cloud never calls an LLM.** It returns a procedure (the plan) and estimates; the daemon
  executes.
- The daemon stays up when the cloud cannot be reached (§11.6).

### 11.2 `POST /cloud/v1/route` request `PlanRequest`

| Field | Type | Required | Meaning |
|:--|:--|:--|:--|
| `category` | `MATH` \| `CODE` \| `SCIENCE` \| `NLP` \| `GENERAL` | yes | The classifier's output. With the classifier switched off (`ORCHELIO_CLASSIFIER=off`): `GENERAL` |
| `format` | `mc` \| `cls` \| `gen` \| `code` | yes | The inferred format (as in §7) |
| `in_tokens` | int ≥ 0 | yes | Estimated number of input tokens (for cost and the context-length guard) |
| `priority` | Priority (§2) | yes | The request's priority (presets already expanded) |
| `pool` | string | yes | The name of the table, for example `ollama-q4`. Names are only ever added |
| `candidates` | string[] (at least 1) | yes | The model ids the daemon narrowed the choice to (ids of the table; §11.4): the models you have ∩ `target` ∩ `allow` − `deny` − those the circuit breaker holds out |
| `declared` | `[{id, quality (1–10), context_window?, provider?, price?}]` | no | §7 `rules.models`: models outside the table, made candidates by the user's quality estimate, for this request only. Declaring a model that is in the table gives 400. A commercial declaration carries `provider` and `price` (`{input, output}`, USD per million tokens) — the cloud does not hold the user's rules, so it cannot weigh the cost without being told the price; a `provider` other than `ollama` without `price` gives 400. A local declaration sends neither |
| `loaded` | string[] | no | The model ids in memory now (the reload cost travels in `speed[id].reload_s`) |
| `speed` | `{<id>: Speed}` | no | Speeds corrected by calibration (`calibrate`) and by recent measurements. Speed = `{sec_per_in_token, sec_per_out_token, reload_s, ttft_ms, ttft_in_tokens}`. `reload_s` is the time to reload a model that is not loaded (0 when it is). `ttft_ms` and `ttft_in_tokens` are optional: the measured time to the first visible character (milliseconds) and the length of the prompt it was measured with (tokens); they are used only for a request whose `streaming` is true. An id that is missing uses the table's value. **Only local models (`provider` is `ollama`) are sent.** The speed of a commercial model depends on the provider's servers and is the same for every user, so the cloud measures it in one place (LLM Monitor); the speed of a local model depends on the user's machine, so the daemon measures it |
| `tests_available` | bool | no (default false) | Visible tests are attached (a code cascade may be a candidate) |
| `conf_supported` | bool | no (default false) | Logprobs are available (a confidence gate may be a candidate) |
| `streaming` | bool | no (default false) | The answer is shown to the user as it arrives. When true, the speed axis is **the time the reader feels, not the time to completion**: the wait ends at the first visible character, and the rest is read as it flows. Thinking happens silently, so thinking time counts as waiting. When false or omitted, the axis is the time to completion. `POST /v1/route` (which only recommends) always counts as false |
| `max_alternatives` | int 0–10 | no (default 3) | Number of runners-up |
| `daemon` | `{version: string, os: string}` | no | The daemon's version and OS (compatibility decisions, statistics) |

```
{
  "category": "CODE", "format": "code", "in_tokens": 412,
  "priority": {"quality": 8, "cost": 2, "speed": 0},
  "pool": "ollama-q4",
  "candidates": ["qwen2.5-coder:3b", "gemma3:4b", "qwen3:4b", "qwen3:8b"],
  "loaded": ["qwen3:4b"],
  "speed": {"qwen3:4b": {"sec_per_in_token": 0.0021, "sec_per_out_token": 0.026, "reload_s": 0.0,
                         "ttft_ms": 1083.6, "ttft_in_tokens": 180},
            "qwen3:8b": {"sec_per_in_token": 0.0035, "sec_per_out_token": 0.046, "reload_s": 3.2}},
  "tests_available": true, "conf_supported": true, "streaming": false,
  "daemon": {"version": "1.0.0", "os": "darwin-arm64"}
}
```

An unknown field gives 400 `invalid_request` (as in §0). An id in `candidates` that the cloud's table
does not have is ignored and the choice is made among the rest (when none is left, 422
`no_candidates`).

### 11.3 `POST /cloud/v1/route` response `PlanResponse`

| Field | Type | Meaning |
|:--|:--|:--|
| `plan` | Plan (below) | The procedure. The daemon's executor runs it as it is |
| `single` | string | The one model to use if one model is to serve the request (the `model` of the daemon's `/v1/route`) |
| `alternatives` | string[] | The runners-up in order of preference (the `alternatives` of the daemon's `/v1/route`) |
| `estimates` | `{chosen: Estimate, baseline: Estimate}` | Estimates. `chosen` = this plan, `baseline` = "always the largest candidate". The daemon records them and uses them for the saving shown by `stats` |
| `rationale` | string | One sentence for explain (English) |
| `ttl_s` | int ≥ 0 | Reserved; always 0. Whether a decision may be reused is decided by versions and the lease (§11.6) |
| `pool_version` | string | The version of the table (shown as `pool_version` by `GET /version`) |
| `plan_token` | string | An opaque token for this decision, issued by the cloud. The daemon stores it with the decision and attaches it to the usage report (§11.8). The daemon never interprets it |
| `monitor_update_no` | int | The update number of LLM Monitor. It grows when the exclusion or the measured speed of a commercial model changes. The daemon uses it as a condition for reading its cache (§11.6) |
| `lease_until` | string (ISO 8601) | Until when this key's lease runs. It is extended whenever the daemon reports usage. After it, cached decisions are no longer used and the cloud is asked again |
| `quota` | `{used: int, limit: int, resets_at: string (ISO 8601)}` | The AI Routing requests of the current period (per account, all keys together). `limit` is the number of free requests; `used` goes above it while the balance pays. Periods are monthly, counted from 00:00 UTC of the day the account's first key was made (a month without that day ends on its last day). `resets_at` is the end of the current period (UTC). The response headers `X-Orchelio-Quota-Used` / `-Limit` / `-Resets-At` carry the same values |
| `billing` | `{state, when_empty, balance_micro: int, price_micro: int}` | How the account's next AI Routing request is paid. `state`: `free` (within the free requests), `paid` (above them; the balance pays `price_micro` per request) or `empty` (above them, and the balance cannot pay one request). `when_empty`: what the account chose for the `empty` state — `cheapest` (the default), `biggest` or `reject` (§11.6). Amounts are whole millionths of a US dollar (500 = $0.0005). The status response (§11.5), the usage response (§11.8) and the `details` of a 429 `quota_exceeded` (§11.7) carry the same object |

Plan:

| Field | Type | Meaning |
|:--|:--|:--|
| `kind` | `single` \| `cascade_parallel` \| `cascade_sequential` \| `agreement_gate` \| `confidence_gate` \| `vote` | The kind of plan |
| `steps` | string[] | The model ids to use, in order (one for `single`) |
| `escalation` | string \| null | The model a gate hands over to on disagreement or low confidence |
| `stop_rule` | string \| null | When a cascade stops (`tests_pass` and the like; read by the executor) |
| `theta` | number \| null | The threshold of a confidence gate |
| `gate` | object \| null | Only for `confidence_gate`: the set of coefficients that turns logprobs into a confidence (`features` / `coef` / `intercept` / `mean` / `scale` …). The daemon's executor uses it as it is |

Estimate: `{"id": string | null, "cost": number, "time_s": number, "acc": number}` (`cost` is in the
table's unit of compute, `acc` is the expected accuracy from 0 to 1; `id` is set for the baseline only).

```
{
  "plan": {"kind": "cascade_sequential", "steps": ["qwen2.5-coder:3b", "gemma3:4b", "qwen3:8b"],
           "escalation": null, "stop_rule": "tests_pass", "theta": null},
  "single": "qwen3:8b",
  "alternatives": ["qwen3:4b", "gemma3:4b"],
  "estimates": {"chosen":   {"id": null,      "cost": 0.42, "time_s": 4.1, "acc": 0.91},
                "baseline": {"id": "qwen3:8b", "cost": 1.00, "time_s": 9.2, "acc": 0.89}},
  "rationale": "CODE/code with visible tests: sequential cascade beats qwen3:8b alone on expected accuracy at 0.42x compute.",
  "ttl_s": 0,
  "pool_version": "2026-09-16",
  "quota": {"used": 1234, "limit": 1000, "resets_at": "2026-10-01T00:00:00Z"},
  "billing": {"state": "paid", "when_empty": "cheapest", "balance_micro": 4883000, "price_micro": 500}
}
```

### 11.4 `GET /cloud/v1/pools/{pool}/models`

The list of the models in the table.

```
{"pool": "ollama-q4", "pool_version": "2026-09-16",
 "models": [{"id": "qwen3:8b", "provider": "ollama", "alias": "qwen3:8b-q4_K_M", "size_b": 8.2, "context_window": 40960, "cold_load_ms": 3200}]}
```

`id` is the name inside the table (used in `candidates`, §11.2). `alias` is the actual name used to
call the backend (the Ollama tag, or the provider's own model name; the daemon matches on it).

Each row also carries:

- `min_plan`: kept so that the shape does not change. Every model's value is `free` and every
  account's `plan` is `free` (§11.5), so no model is left out because of it.
- `reason_effort`: the key of a model's statistics is made of its name and the thinking strength
  (`claude-haiku-5-5_medium`, not `claude-haiku-5-5`), so the daemon needs it to rebuild that key.
- `routing`: present, with the value `false`, on a model that is listed and can be used by name but
  that AI Routing never chooses. A request that names the model, or a rule that sends requests to it
  (`use`, `rules.fallback`), is answered by it. It is not among the `candidates` the daemon sends
  (§11.2), not a runner-up, not the model used when there is no selection (§11.6), and not the
  baseline of the savings. A row without the field can be chosen.

With `?installed=<id>,<id>,…` (the models the daemon has), the response gains `suggestions`: the
models in the table that you do not have and that would raise the expected accuracy, with where and
by how many points (the "Worth adding" of `status`). It needs the statistics, so the cloud computes
it. Each item carries `mid` (the statistics key) as well, so that the receiver can tell the provider
— and does not suggest `ollama pull` for a commercial model.

```
{"pool": "ollama-q4", "pool_version": "2026-09-16", "models": [...],
 "suggestions": [{"id": "qwen2.5-coder:3b", "best_gain_pt": 21.0, "where": "CODE/code", "beats": "gemma3:4b",
                  "per_slot": {"CODE/code": 21.0, "CODE": 12.5}}]}
```

The daemon fetches this list at start and saves it as `<config dir>/pools/<pool>/models.json`; when
the fetch fails it uses the last saved copy, and when there is none, the list shipped in the package.
The CLI commands that read the table (`status`, `rules …`, `calibrate`) fetch it first in the same
way, so that switching pools with `ORCHELIO_CLOUD_POOL` and using only the CLI still shows the right
list. `status` says in its `Model list:` line whether the list came from the cloud or from the saved
copy.

### 11.5 `GET /cloud/v1/status`

The state of the Cloud API Key, shown in the cloud lines of `orchelio status`.

```
{"key": {"created": "2026-09-30T09:00:00Z", "revoked": false},
 "plan": "free",
 "quota": {"used": 1234, "limit": 1000, "resets_at": "2026-10-01T00:00:00Z"},
 "pools": ["ollama-q4"],
 "pool_versions": {"ollama-q4": "2026-10-14", "commercial-api": "2026-10-14"}, "monitor_update_no": 418,
 "lease_until": "2026-10-26T04:15:00Z",
 "usage": {"last_report_at": "2026-10-19T04:10:00Z", "consistent": true},
 "billing": {"state": "paid", "when_empty": "cheapest", "balance_micro": 4883000, "price_micro": 500},
 "latest_daemon_version": "1.0.0"}
```

`plan` is kept so that the shape does not change; it decides nothing. `billing`
is the object of §11.3; `orchelio status` shows the balance from it.

`latest_daemon_version` is the newest released version of the daemon, or null when the cloud does
not say. A daemon whose own version is older says so in `orchelio status` and once when `serve`
starts, with the command that upgrades it. It never upgrades itself. Only plain dotted numbers are
compared (`1.0.1` is newer than `1.0.0`); anything else is ignored.

While it runs, the daemon reads this every 5 minutes. When the table's version or the Monitor's
update number has moved, it marks its cache as old (§11.6), and it notes the end of the lease.
While `billing.state` is `empty` it reads every minute instead — every 10 seconds when
`billing.when_empty` is `reject` — so that a top-up or a new period is noticed quickly (§11.6).

When `usage.consistent` is false, the usage reports and the cloud's own counts disagree (§11.9); the
`status` command shows it under "Needs attention".

### 11.6 The daemon's side (fallback and cache)

- The cache key is (`category`, `format`, `priority`, the set of `candidates`, the set of `loaded`,
  `tests_available`, `conf_supported`, `streaming`). `streaming` is part of it because the speed axis
  differs, so the same shape gets a different decision.
- The cache lives in `<config dir>/plan_cache.json`, holds at most 5,000 entries, and drops the
  oldest first. Each entry carries its `plan_token`, `pool_version` and `monitor_update_no`.
- The order in which a plan is found:
  0. **the free requests are used and the balance is empty** (`billing.state` is `empty`, as last
     heard from the cloud): the account's choice decides, and none of the steps below runs.
     `cheapest` → the cheapest model among the candidates; `biggest` → the most expensive one (both:
     input and output price added one to one, a local model's size and a commercial model's price on
     one scale; source `default`, and the response carries `X-Orchelio-Balance: empty`); `reject` →
     402 `payment_required` (§8). Cached decisions are not used, `fallback` of §7 is not consulted,
     and the cloud is not asked per request: the daemon re-reads the status (§11.5) every minute
     (every 10 seconds for `reject`) and returns to the steps below when the state is no longer
     `empty`, or at `resets_at`. What was last heard is kept on disk and stays in force while the
     cloud cannot be reached, across restarts too;
  1. a cached decision with the same table version and the same update number, inside the lease →
     source `cache`;
  2. the cloud → source `cloud` (the response goes into the cache);
  3. when the cloud cannot be reached (connection failure, 5xx, a timeout of 2 seconds by default) or
     answers 429 `rate_limited`: a cached decision of another version or past the lease → source `cache`
     (`fallback_reason` says why);
  4. a static rule (a model written in the `routes` / `fallback` of §7) → source `static`;
  5. the default model (when `fallback` is `dynamic`: the cheapest model among the candidates, by the
     same measure as step 0; for local models that is the smallest one) → source `default`. Nothing
     has selected a model at this point, so the default does not spend more than it must; to use
     another model here, name it in `fallback` (§7).
- When the version or the update number moves, the entries concerned are only marked as old, not
  dropped (offline, step 3 uses them). The same goes for an expired lease.
- A request decided at step 1 makes no call to the cloud. Every repetition of the same combination
  is such a request.
- The source goes into the record (`plan_source`), the response header `X-Orchelio-Plan-Source`, the
  `explain` summary and the breakdowns of `stats` / `status`. A 429 for an exceeded free quota is
  counted separately and shown by `status`. Nothing fails silently.

### 11.7 Errors (cloud)

| `code` | HTTP | When | What the daemon does |
|:--|:--|:--|:--|
| `invalid_request` | 400 | Wrong shape, unknown field | A bug in the daemon. The fallback of §11.6, and a log line |
| `unauthorized` | 401 | Key missing or invalid | Fallback. `status` says that `orchelio login` is needed |
| `key_revoked` | 403 | A revoked key | The same |
| `no_candidates` | 422 | No candidate is in the table | The daemon answers 422 `no_candidates` too |
| `quota_exceeded` | 429 | The free requests of the period are used and the balance cannot pay one request (`details` carries `quota`, `billing` and a URL about topping up) | Step 0 of §11.6: what the account chose in `billing.when_empty` |
| `rate_limited` | 429 | The per-second / per-minute limit (with `Retry-After`) | Fallback (no retry) |
| `cloud_unavailable` | 503 | Maintenance, overload | Fallback |

The envelope is the one of §8, `{"error": {"code", "message", "details"}}`. This table lists the
cloud's errors; it is separate from the daemon's table in §8 (the only one `test_contract_doc.py`
checks).

### 11.8 `POST /cloud/v1/usage` usage report `UsageReport`

The daemon counts the requests it routed and reports them; the cloud counts the free quota (`quota`)
from that. **Neither text nor identifiers are included**: what is sent is the same kind of fields as
in §11.2 (category, format, User Priority), the token of the decision used, and counts.

- Reports are bundled and sent once every 60 seconds. When the cloud cannot be reached they stay on
  the machine and go out together the next time it can. What is still unsent is tracked in the
  `reported` column of the record database (`records.sqlite`).
- Each record includes the hash of the record before it (`chain`); a report carries the hash at the
  head (`chain_head`).
- Only requests of source `cache` are counted. A request of source `cloud` was already counted by the
  cloud when it received `POST /cloud/v1/route` (nothing is counted twice). `static`, `default` and
  pass-through requests are not counted (they do not use the cloud's table).

```
{"daemon": {"version": "1.0.0", "os": "darwin-x86_64"},
 "chain_head": "9f2a…",
 "items": [
   {"plan_token": "eyJ…", "n": 37, "category": "CODE", "format": "code",
    "priority": {"quality": 4, "cost": 3, "speed": 3}, "kind": "single", "plan_source": "cache",
    "first_at": "2026-10-19T04:09:12Z", "last_at": "2026-10-19T04:10:08Z"}
 ]}
```

Response: `{"accepted": 37, "rejected": 0, "quota": {...}, "lease_until": "2026-10-26T04:15:00Z",
"billing": {...}}`. An item whose token cannot be verified is counted in `rejected`, with the reason in
`details`. This endpoint answers 200 even when the free requests are used (reporting is never
stopped). Reported requests above the free requests are paid from the balance as far as it goes; the
rest is counted and not charged — the balance never goes below zero.

### 11.9 The cloud's side (reconciliation)

The cloud issues and verifies the tokens, and compares the usage reports of a key with its own
records. When they do not fit together it sets `usage.consistent = false` (§11.5), which the daemon
shows under "Needs attention".

### 11.10 `POST /cloud/v1/stats` usage statistics `StatsReport`

A daemon with a Cloud API Key reports how it is used: daily sums, for AI Routing and also for the
requests that otherwise never reach the cloud (a rule's fixed model, a model named in the request).
The numbers are used to improve the product. They are not billed, they do not count against the free
requests, and they move no lease.

- **On by default, and only with a key.** A daemon without a Cloud API Key sends nothing. With a key,
  `ORCHELIO_USAGE_STATS=off` stops the reports and changes nothing else. A request handled while the
  reports are off, or before there is a key, is never reported, also not after they are switched on.
  `orchelio login` says that
  statistics are sent, and `orchelio status` shows whether they are on.
- **Sums, never requests.** An item is the sum over the requests of one UTC day that share a way of
  routing, a model, a category, a format and a kind of client. No request id, no time of day, no rule,
  no text.
- **No name the user made up.** A model that is not in the cloud's tables (§11.4) is reported as
  `other`, and so is a client that is not in the daemon's fixed list. The cloud applies the same two
  lists again to what it receives.
- Reports go every 15 minutes while `serve` runs. A report the cloud did not take stays on the machine
  and goes with the next one (the `stats_reported` column of the record database). A recommendation
  (`POST /v1/route`) ran no model and is not counted.

| Field | Type | Meaning |
|:--|:--|:--|
| `day` | `YYYY-MM-DD` | The UTC day of the requests |
| `routing` | `ai` \| `rules` \| `direct` \| `default` | How the model was chosen: AI Routing (plan source `cloud` or `cache`), a rule's fixed model (`static`), a model named in the request (pass-through), or no selection (`default`) |
| `provider`, `model` | string | The model that answered, by its public id; `other` for a model outside the tables; `none` when the request failed before a model was chosen |
| `category`, `format` | as in §11.2, or null | Null when the request was not classified |
| `client` | string | The kind of tool, from the start of its `User-Agent` (`openai-python`, `curl`, …), `other`, or `unknown` when there was none. The header itself is neither stored nor sent |
| `n`, `errors`, `failovers`, `streamed` | int | Requests; those that failed; those answered by another model after a failure; those answered as a stream |
| `tokens_in`, `tokens_out` | int | Sums over the requests that did not fail |
| `total_ms`, `router_ms` | number | Sums of the time to completion (requests that did not fail) and of the time spent choosing (all) |
| `ttft_ms`, `ttft_n` | number, int | Sum of the time to the first visible character, and the number of streamed requests it was measured for |

```
{"daemon": {"version": "1.0.0", "os": "darwin-arm64", "install": "pip", "python": "3.12"},
 "items": [
   {"day": "2026-12-14", "routing": "rules", "provider": "ollama", "model": "qwen3:8b",
    "category": "CODE", "format": "code", "client": "openai-python",
    "n": 37, "errors": 1, "failovers": 0, "streamed": 30,
    "tokens_in": 15240, "tokens_out": 8120, "total_ms": 148200.0, "router_ms": 610.5,
    "ttft_ms": 21400.0, "ttft_n": 30}
 ]}
```

`daemon.install` is `pip` or `docker`; `daemon.python` is the major and minor version. Response:
`{"accepted": 37, "rejected": 0, "details": []}`. An item whose day is more than 90 days old or in the
future is counted in `rejected`. An unknown field gives 400 `invalid_request`, as everywhere.
