# Changelog

## 1.0.2

- Fixed: a new installation could not classify requests, because version 1 of the `tokenizers` library
  changed its interface. Orchelio now asks for a version below 1.

## 1.0.1

- `orchelio rules init` without a Cloud API Key now lists every usable LLM, so rules can be written
  before signing up. It used to offer AI Routing only, which needs a key.
- README: how to try Orchelio without an account, and a more precise description of where prompts go.

## 1.0.0

First public release.

- OpenAI-compatible `POST /v1/chat/completions` with `model="orchelio"` (optional `priority`, `tests`,
  `target`), presets (`orchelio:balanced`, `orchelio:quality`, `orchelio:fast`, `orchelio:frugal`),
  pass-through of any other model name, streaming.
- `POST /v1/route` (recommendation only), `GET /v1/explain/{id}`, `GET /v1/models`, `GET /v1/stats`,
  `/version`, `/healthz`.
- AI Routing: the daemon sends Orchelio Cloud only what it needs to choose an LLM, such as the prompt's
  type and format and your User Priority — never the text — and runs the plan it gets back on your
  machine. Without the cloud (no key yet, or offline) requests keep working: last plan → your rules →
  the cheapest available LLM, and the response says so (`X-Orchelio-Plan-Source`).
- Pricing of AI Routing: a free quota per period, then a prepaid balance. When the quota is used up and
  the balance is empty, requests that would go to AI Routing are handled the way the account chose: the
  cheapest LLM, the most expensive LLM, or 402 `payment_required`. The daemon itself is free.
- Rule-Based Routing (`routing_rules.yaml`): routes by format / category / priority / input length /
  regex, fallback, allow / deny, default priority. `orchelio rules init`, `rules check`, `rules test`.
- Ollama LLMs and commercial LLMs (OpenAI, xAI, Google, Anthropic) in one pool. Provider API Keys stay on
  your machine (`orchelio providers set <provider>`); the daemon calls the provider itself.
- Two keys of Orchelio's own: the Cloud API Key (`ock_...`, from orchelio.com, `orchelio login`) and the
  Daemon API Key (any string you choose; required only when the daemon listens beyond loopback).
- Failover to the next LLM, context-length guard, circuit breaker.
- CLI: `serve`, `status`, `login`, `providers`, `rules`, `calibrate` (per-machine speed), `explain`,
  `tail`, `stats` (usage, and the comparison with always using the biggest LLM), `version`.
- Records in SQLite; no prompt text is stored.
- Usage statistics: with a Cloud API Key, the daemon sends Orchelio Cloud daily counts by kind of
  request and by model (requests, errors, tokens, time), never prompts or answers.
  `orchelio status` shows whether it is on.
- `orchelio status` and `orchelio serve` say when a newer version is available.
- Measured tables for 30 open-source LLMs and 14 commercial ones.
- `pip install orchelio` (Python 3.11–3.13, no torch) and a Docker image.
