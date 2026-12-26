# Orchelio — Route Every Prompt to Its Best LLM

A priority-aware, prompt-blind router for Ollama and commercial LLMs.

Change one line in your code or tool, and every request is routed to the LLM that is best for it — among
the Ollama LLMs you have installed and the commercial LLMs you hold a key for. Picked from
measured results and called directly from your machine; prompts, answers and provider keys are never
sent to Orchelio Cloud.

Orchelio Daemon is free and open source. AI Routing has a free quota; beyond it, it is paid from a
prepaid balance. See [orchelio.com/dev/pricing](https://orchelio.com/dev/pricing).

**Site: [orchelio.com](https://orchelio.com) · Developer docs: [orchelio.com/dev](https://orchelio.com/dev)**
(this page is the short version; the docs have every step, tool by tool).

## Why Orchelio

Building on LLMs runs into four problems: **costs that balloon**, **performance that varies**, **vendor
lock-in**, and **the risk of leaking prompts**. Orchelio solves them with an intelligent layer between
your application and the LLMs.

- **Lower AI costs.** Lightweight LLMs for simple tasks, high-quality LLMs for hard reasoning —
  decided per prompt. Answer quality is kept while API bills and self-hosted GPU load drop sharply.
  Measured with open-source LLMs on one GPU: GPU power consumption fell by 68% and running time was
  roughly halved, while 87–97% of answer quality was retained
  ([details](https://orchelio.com/dev/performance#gpu-power)).
- **Faster answers.** Orchelio watches the speed and health of each LLM and uses them in routing.
  When you prioritize speed, fast LLMs are picked.
- **No vendor lock-in.** One provider's outage, price change or quality dip stops being your problem:
  Orchelio always has an available, best-fit route — local or commercial.
- **Your prompts stay out of our cloud.** Orchelio Cloud receives only what it needs to choose an LLM, such as the
  prompt's type and format and your User Priority. Prompts and answers never pass through it; the
  decision to call and the call itself happen on your machine, in Orchelio Daemon.
  With a Cloud API Key, Orchelio Daemon also sends usage statistics — daily counts by kind of request
  and by LLM, never a prompt or an answer. What is sent is listed in the
  [Privacy Policy](https://orchelio.com/legal/privacy).

## Two ways to route

**Rule-Based Routing — you decide, in advance.** You write conditions in `routing_rules.yaml` and name
the LLM for each: "requests Open WebUI sends in the background → the smallest LLM", "code → my
coder", "long inputs → a bigger LLM". Deterministic, instant, works offline, never asks the
cloud. Use it for the requests you already know the answer to.

**AI Routing — Orchelio decides, per request.** For everything the rules leave open, Orchelio Cloud
picks the LLM from measured results — accuracy for this type of prompt and output format, price,
speed — weighted by the User Priority you give (quality / cost / speed). It adapts as LLMs, prices and
availability change, and it is how a mixed pool of local and commercial LLMs gets used well without
you maintaining the logic.

Rules run first; what they do not catch goes to AI Routing. Neither sends the prompt, the answer or your
provider keys to Orchelio Cloud. With Ollama on your machine, prompts stay there; when a commercial LLM
is used, the daemon sends the prompt directly to that provider, with your key.

## Architecture (the short version)

```
your code / tool  ──OpenAI-compatible──►  Orchelio Daemon (your machine)  ──►  Ollama
                                            classifies · applies rules ·      ──►  OpenAI / xAI / Google / Anthropic
                                            calls the LLM · keeps records            (with your keys, from the daemon)
                                                    │
                              prompt type, format, User Priority, your LLMs …  (never the text)
                                                    ▼
                                            Orchelio Cloud  ──►  "use this LLM (and these as backup)"
```

The daemon is not a relay: it is the one that calls Ollama or the provider, directly from your machine.
The cloud only answers *which* LLM. Without the cloud (no key yet, or offline) the daemon
keeps answering with your rules or the cheapest available LLM. When the free quota is used up and the
balance is empty, requests that would go to AI Routing are handled the way you chose on the billing
page: the cheapest LLM, the most expensive LLM, or the request is rejected.
Details: [orchelio.com/dev/architecture](https://orchelio.com/dev/architecture).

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

## Quickstart — Ollama / open-source models

```
pip install orchelio              # Python 3.11–3.13; verified on macOS and Linux (Windows: not yet verified)
orchelio login ock_...            # your Cloud API Key (link below)
orchelio serve                    # http://127.0.0.1:8765/v1  (foreground; see the docs to keep it running)
```

Get your Cloud API Key at **[orchelio.com/dev/keys](https://orchelio.com/dev/keys)**.
Then point your code at the daemon:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")        # was http://127.0.0.1:11434/v1
resp = client.chat.completions.create(
    model="orchelio",                                                       # was "qwen3:8b"
    messages=[{"role": "user", "content": "A train travels 60 km in 45 minutes. Speed in km/h?"}],
    extra_body={"priority": {"quality": 8, "cost": 2, "speed": 0}},         # optional; or model="orchelio:balanced"
)
print(resp.model)                       # the LLM that actually answered, e.g. "gemma3:4b"
print(resp.choices[0].message.content)
```

`orchelio status` tells you which measured LLMs you have, which are worth pulling, and whether the key
works. Full walkthrough: [orchelio.com/dev/quickstart](https://orchelio.com/dev/quickstart).

## Quickstart — commercial APIs

```
pip install orchelio              # Python 3.11–3.13; verified on macOS and Linux (Windows: not yet verified)
orchelio login ock_...            # your Cloud API Key (link below)
orchelio providers set openai     # your OpenAI key (also: anthropic / google / xai) — the daemon will call the provider with it
orchelio serve                    # http://127.0.0.1:8765/v1
```

Get your Cloud API Key at **[orchelio.com/dev/keys](https://orchelio.com/dev/keys)**; the Provider API Key
is the one from the provider's own console. Then move that key out of your code:

```python
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])                       # was: → api.openai.com
client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")       # now: → the daemon
# model="gpt-6.1-sol"  ->  model="orchelio"      (the key now lives in the daemon, not in the app)
```

Your LLM bill still comes from the provider; Orchelio only decides which LLM answers. An LLM name
(`"gpt-6.1-sol"`, `"qwen3:8b"`) still works as `model` and is passed straight through, so the switch is
reversible per request. Walkthrough: [orchelio.com/dev/quickstart](https://orchelio.com/dev/quickstart).

## Works with

Anything with an "OpenAI-compatible base URL" setting — set the URL to the daemon and `model` to
`orchelio` (or `orchelio:balanced` / `:quality` / `:fast` / `:frugal`). Verified, with step-by-step
pages: **Open WebUI**, **Continue** (VS Code / JetBrains), **Aider**, **LangChain**, **LiteLLM**, the
**OpenAI SDK** (Python, Node) and **curl**. Cline / Roo and other OpenAI-compatible providers should work
the same way (not yet verified by us). Per-tool settings, including the rules each tool benefits from:
[orchelio.com/dev/api_reference/tools](https://orchelio.com/dev/api_reference/tools).

## Three keys, and which goes where

| | Cloud API Key | Daemon API Key | Provider API Key |
|:--|:--|:--|:--|
| between | the daemon → Orchelio Cloud | your tools → the daemon | the daemon → OpenAI / xAI / Google / Anthropic |
| you get it | [orchelio.com/dev/keys](https://orchelio.com/dev/keys), then `orchelio login ock_...` | any string, `orchelio serve --daemon-api-key ...`; needed only beyond 127.0.0.1 | the provider's console, `orchelio providers set <provider>` |

[orchelio.com/dev/api_reference/settings](https://orchelio.com/dev/api_reference/settings) has the full
list of settings and environment variables.

## Learn more

- [Quickstart](https://orchelio.com/dev/quickstart) — both scenes, step by step, with what you should see.
- [Tool Setup](https://orchelio.com/dev/api_reference/tools) — Open WebUI, Continue, Aider, LangChain, LiteLLM, SDKs.
- [Rule-Based Routing](https://orchelio.com/dev/api_reference/static_routing) — `routing_rules.yaml`,
  `orchelio rules init` (a short dialogue with measured presets per tool), `rules check`, `rules test`.
- [User Priority](https://orchelio.com/dev/api_reference/priority) — what quality / cost / speed mean and what you get.
- [Supported LLMs](https://orchelio.com/dev/models) — the measured LLMs; [adding one that is not listed](https://orchelio.com/dev/api_reference/extension) (your fine-tune, a brand-new commercial LLM, any provider).
- [Pricing](https://orchelio.com/dev/pricing) — the free quota and the prepaid balance for AI Routing.
- [Glossary](https://orchelio.com/dev/api_reference/glossary) — every term and command on one page.
- Source and daemon details: [github.com/orchelio/orchelio](https://github.com/orchelio/orchelio) (Apache-2.0).

Orchelio's routing technology is patent pending.

## What is not in 1.0

Tool calling / function calling, images, a TypeScript SDK, managing several machines' daemons from one
place. The measured tables cover 30 open-source LLMs and 14 commercial ones; any other LLM is pass-through
only unless you declare it in `routing_rules.yaml` (then it is a candidate with your own quality estimate).

Python 3.10 is not supported. The packages still install on it, but Python 3.10 reached end of life in
October 2026, and a dependency (`filelock`) has known vulnerabilities whose fixes need Python 3.11 or later.
