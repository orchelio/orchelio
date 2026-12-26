# Orchelio — Route Every Prompt to Its Best LLM

A priority-aware, prompt-blind router for Ollama and commercial LLMs.

Change one line in your code or tool, and every request is routed to the LLM that is best for it — among
the Ollama LLMs you have installed and the commercial LLMs you hold a key for. Picked from measured
results and called directly from your machine; prompts, answers and provider keys are never sent to
Orchelio Cloud.

## Try it without an account

With Ollama running and at least two LLMs installed:

```
pip install orchelio     # Python 3.11–3.13, macOS or Linux
orchelio rules init      # a short dialogue: which LLM for which kind of request
orchelio serve           # http://127.0.0.1:8765/v1
```

Point any OpenAI-compatible tool at that URL and set the model to `orchelio`. Your rules pick the LLM;
anything they do not cover goes to the cheapest one available, so choose an LLM for each kind of request
you care about. AI Routing, where Orchelio picks per request, needs a free Cloud API Key.

## Links

- **Site**: [orchelio.com](https://orchelio.com) · **Developer docs**: [orchelio.com/dev](https://orchelio.com/dev)
- **Install and quickstart**: [`packages/orchelio/README.md`](packages/orchelio/README.md) (the same page as on PyPI)
- **Tool by tool**: [`docs/integrations.md`](docs/integrations.md) (Open WebUI, Continue, Aider, LangChain, LiteLLM, …)

The daemon is Apache-2.0. The LLM selection runs in Orchelio Cloud (a separate, private repository) and
receives only what it needs to choose an LLM, such as the prompt's type and format and your User
Priority — never the text. With a Cloud API Key the daemon also sends usage statistics (daily counts by
kind of request and by LLM, no prompts or answers).

Orchelio Daemon is free and open source. AI Routing has a free quota; beyond it, it is paid from a
prepaid balance. See [orchelio.com/dev/pricing](https://orchelio.com/dev/pricing).

Orchelio's routing technology is patent pending.

## This repository (for contributors)

```
docs/contract_v1.md        the API contract (source of truth for all packages)
docs/integrations.md       how to point each tool at the daemon
examples/                  before.py / after.py per tool (OpenAI SDK, LangChain, LiteLLM) + Aider / Open WebUI / Continue notes
packages/orchelio/         the distribution users install: contract types, branding, user README
packages/orchelio-core/    the text side of routing: the category classifier, format inference, cost /
                           time estimates. The selection itself runs in the cloud
packages/orchelio-daemon/  the daemon: OpenAI-compatible server, executor, pool management,
                           calibration, records, CLI (serve / status / login / providers / rules /
                           calibrate / explain / stats / tail / version)
scripts/                   smoke_ollama.py, check_branding.sh, audit.sh, measure_e2e.py
Dockerfile, docker-compose.yml, .github/workflows/ci.yml
```

## Development

```
uv python install 3.12          # once. development / server runtime is 3.12
uv sync --all-packages          # creates .venv, installs packages + dev group
uv run pytest -q
uv run ruff check .
bash scripts/check_branding.sh  # bash, not sh (the scripts use pipefail; ubuntu's sh is dash)
bash scripts/audit.sh           # pip-audit over the locked runtime dependencies (also a CI job)
uv build --all-packages         # wheels into dist/
```

## Shipping shape

`pip install orchelio` installs the whole product without torch: the daemon, static rules, records, and
the category classifier (multilingual MiniLM-L12 on ONNX Runtime; its embedding model is fetched from
Hugging Face on first start and cached). The tables and the selection live in Orchelio Cloud
(`orchelio login <Cloud API Key>`): the daemon sends a text-free description of each request and runs the
plan it gets back; no part of this repository chooses an LLM. The three distributions (`orchelio`,
`orchelio-core`, `orchelio-daemon`) are one workspace and are versioned together.
