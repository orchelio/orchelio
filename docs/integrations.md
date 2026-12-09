# Connecting tools to Orchelio

**Before any of this**: the daemon must be running on the machine the tool talks to, with a Cloud API
Key saved — `pip install orchelio`, then `orchelio login ock_...` (the key is made on
[orchelio.com/dev/keys](https://orchelio.com/dev/keys), shown once), then `orchelio serve`. Without the
key the daemon still works but only with your rules and the cheapest available LLM; the steps are in
the quickstart of the [README](../packages/orchelio/README.md).

The daemon is an OpenAI-compatible server on `http://127.0.0.1:8765/v1`. Every tool below only needs
two settings: the **base URL** and the **model name** (`orchelio`, a preset like `orchelio:balanced`, or
`orchelio:q8c2s0`). The API key can be any string on loopback; when the daemon listens on another
interface (Docker, LAN) it must be the Daemon API Key (`ORCHELIO_DAEMON_API_KEY`). It is **not** your Cloud API Key
(`ock_...`): that one is given to `orchelio login` on the machine that runs the daemon and never to a
tool (see "Three keys, and which goes where" in the [README](../packages/orchelio/README.md#three-keys-and-which-goes-where)).

`GET /v1/models` lists `orchelio`, the four presets, every installed Ollama LLM and the commercial LLMs
whose provider has a key, so tools that fetch the model list show Orchelio next to the plain LLMs.
Runnable before / after programs for the SDKs, and the
step-by-step for the applications, are in [`examples/`](../examples/README.md).

| tool | status |
|:--|:--|
| OpenAI Python SDK | verified on hardware (`scripts/smoke_ollama.py`) |
| curl / httpx | verified on hardware |
| LangChain (`ChatOpenAI`), LiteLLM | verified on hardware (`examples/`) |
| Open WebUI | verified on hardware: connection added in Settings → Connections, `orchelio` in the model picker, chat routed (4/3/3). Note: Open WebUI also sends background requests (title / tags / follow-ups) through the same model |
| Aider | verified on hardware: `aider --model openai/orchelio:quality` created a file through the daemon (`examples/aider/`) |
| Continue (VS Code) | verified on hardware: `examples/continue/config.yaml`, chat answered through the daemon. Use **Chat** mode; Agent mode expects tool calls, which v1 does not support (the model then prints tool-call text) |
| OpenAI Node SDK | verified on hardware (openai 7.25 / Node 22, `examples/openai_node/smoke.mjs` 11/11: models, `priority`, headers via `.withResponse()`, streaming with usage, pass-through, `max_tokens`, error shapes, explain) |

## OpenAI Python SDK

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")
resp = client.chat.completions.create(
    model="orchelio",
    messages=[{"role": "user", "content": "..."}],
    extra_body={"priority": {"quality": 8, "cost": 2, "speed": 0}},   # optional; or use model="orchelio:q8c2s0"
)
print(resp.model, resp.choices[0].message.content)
```

If the program used to call a commercial API directly (`api.openai.com`), the same two settings change,
and the Provider API Key leaves your code: `orchelio providers set openai` gives it to the daemon once, and the
SDK's `api_key` becomes any string. Before / after: [`examples/openai_api/`](../examples/openai_api/).


Streaming works as usual (`stream=True`). `max_tokens`, `stop`, `temperature`, `top_p`, `seed` and the
penalties are honoured; `tools`, `response_format`, `n` are accepted and ignored (v1 is text only).

## OpenAI Node SDK

```ts
import OpenAI from "openai";
const client = new OpenAI({ baseURL: "http://127.0.0.1:8765/v1", apiKey: "local" });
const resp = await client.chat.completions.create({
  model: "orchelio:balanced",
  messages: [{ role: "user", content: "..." }],
  // @ts-expect-error Orchelio extension
  priority: { quality: 8, cost: 2, speed: 0 },
});
```

## curl

```
curl -s http://127.0.0.1:8765/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"orchelio:fast","messages":[{"role":"user","content":"What is the capital of France?"}]}'
```

## Open WebUI

Settings → Connections → OpenAI API: URL `http://host.docker.internal:8765/v1` (Open WebUI usually runs in
Docker; use `http://127.0.0.1:8765/v1` when it runs directly on the host), key `local`. Save, then pick
`orchelio` (or a preset) in the model selector. Open WebUI sends `stream: true`, `temperature`, and
`max_tokens`; all handled. On Linux, a container reaches the host only when the daemon listens beyond
127.0.0.1 (`orchelio serve --host 0.0.0.0 --daemon-api-key ...`; the key then goes into Open WebUI).

When the daemon runs in a container too (the "one machine at home serves the family" case): put both
containers on one network (`docker network connect orchelio_default open-webui`) and use
the daemon's container name — URL `http://orchelio-daemon-1:8765/v1`, key = the Daemon API Key (a
container listens beyond loopback, so the key is required; a request without it gets 401). Write the
Open WebUI preset inside the container before the first conversation —
`docker exec orchelio-daemon-1 orchelio rules init --preset open-webui --priority balanced --yes` —
or every background request (chat title, tags, follow-up questions) takes a full routed answer: measured
23–30 s each for a title on a CPU-only machine, against 2.4 s with the preset.

## Continue (VS Code / JetBrains)

`~/.continue/config.yaml`:

```yaml
models:
  - name: Orchelio Balanced
    provider: openai
    model: orchelio:balanced
    apiBase: http://127.0.0.1:8765/v1
    apiKey: local
  - name: Orchelio Quality
    provider: openai
    model: orchelio:quality
    apiBase: http://127.0.0.1:8765/v1
    apiKey: local
```

(Older `config.json`: the same four fields under `"models"`.) Continue's autocomplete role expects a
completion-style model; use Orchelio for chat / edit roles.

## Aider

Aider talks through LiteLLM, so the model gets the `openai/` prefix:

```
export OPENAI_API_BASE=http://127.0.0.1:8765/v1
export OPENAI_API_KEY=local
aider --model openai/orchelio:quality
```

Aider sends `stream: true` and `temperature`; both handled. Note Aider's edit formats expect strong
models; `orchelio:quality` (10/0/0) is the sensible choice, and `orchelio:q8c2s0` when you want the
code cascade to try a small coder first — pass tests through Aider's `/test` command, not through the
API (the daemon's `tests` field is not exposed by Aider).

## LangChain

```python
from langchain_openai import ChatOpenAI
llm = ChatOpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local", model="orchelio",
                 extra_body={"priority": {"quality": 8, "cost": 2, "speed": 0}})
llm.invoke("...")
```

## LiteLLM

```python
from litellm import completion
completion(model="openai/orchelio:balanced", api_base="http://127.0.0.1:8765/v1", api_key="local",
           messages=[{"role": "user", "content": "..."}])
```

As a LiteLLM proxy entry (`config.yaml`):

```yaml
model_list:
  - model_name: orchelio
    litellm_params:
      model: openai/orchelio
      api_base: http://127.0.0.1:8765/v1
      api_key: local
```

## Docker clients

When the daemon runs in Docker (`docker run … -e ORCHELIO_DAEMON_API_KEY=…`), use that Daemon API Key as the tool's API key
and `http://127.0.0.1:8765/v1` from the host. From another container use the compose service name
(`http://daemon:8765/v1`).

## Checking what happened

Every response carries `X-Request-Id`. `GET /v1/explain/<id>` (or `orchelio explain <id>`) says which
model answered and why; `orchelio stats` aggregates over time.
