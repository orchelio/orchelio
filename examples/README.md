# Examples: the same program before and after the router

Each directory has `before.py` (how people call Ollama today) and `after.py` (the same program pointed at
the router). Diff the two to see the change; run both to see the difference in what answers.

```
pip install orchelio                           # the router (once); then the key, made on orchelio.com/dev/keys:
orchelio login ock_...                         # (without it: your rules and the cheapest available LLM, no selection)
pip install -r examples/requirements.txt      # openai, langchain-openai, litellm
orchelio serve                                 # in another terminal (venv with the router)
python3 examples/openai_sdk/before.py && python3 examples/openai_sdk/after.py
python3 examples/langchain/before.py  && python3 examples/langchain/after.py
python3 examples/litellm/before.py    && python3 examples/litellm/after.py
```

| directory | tool | what changes |
|:--|:--|:--|
| `openai_sdk/` | OpenAI Python SDK | `base_url` port, `model`, optional `extra_body={"priority": …}` |
| `openai_api/` | OpenAI Python SDK, **coming from a commercial API** | `base_url` (was api.openai.com), `model`, and the Provider API Key moves out of the program into the daemon (`orchelio providers set openai`) |
| `openai_node/` | OpenAI Node SDK (`smoke.mjs`, 11 checks) and a web app that streams to the browser (`stream_server.mjs`) | `baseURL`, `model`, `priority` as an extra body field; `npm install openai` then `node smoke.mjs`. The streaming demo needs no dependencies: `node stream_server.mjs` then open http://127.0.0.1:8788 |
| `langchain/` | LangChain `ChatOpenAI` | `base_url`, `model`, optional `extra_body` |
| `litellm/` | LiteLLM | `model="openai/orchelio…"` + `api_base` (instead of `ollama/…`) |
| `aider/` | Aider (terminal pair programmer) | two environment variables and `--model` — see its README |
| `open_webui/` | Open WebUI (chat UI) | one connection in the settings screen — see its README |
| `continue/` | Continue (VS Code / JetBrains) | a `config.yaml` block |

Each program ends with a table: seconds per request (speed) and a compute proxy, model size in billion
parameters × tokens (cost, the daemon's own notion). Two things to know when comparing:

- **Thinking mode.** The `before.py` programs are an unchanged Ollama setup: `qwen3:8b` through Ollama's
  OpenAI endpoint, where thinking is on and cannot be switched off (we tried `think: false` in the body and
  Qwen3's `/no_think`). The reasoning tokens are hidden from `content` but counted and paid for: ~150
  completion tokens and 20+ seconds on CPU to say "Paris". The router runs routed requests with thinking off
  (Ollama's native `think` field) and temperature 0.
  So part of the before/after difference is the execution setting and part is the routing; `after.py`'s
  per-request model column shows which model was used, and the token column shows the setting effect.
  Pass-through requests through the router (a plain model name) keep Ollama's defaults, thinking included.
- **Token counts.** Ollama reports only the prompt tokens it actually evaluated (a cached prefix is
  excluded), so `in_tok` varies between runs.

- **`max_tokens` counts the hidden reasoning.** With `max_tokens=200` the `before.py` answers came back
  empty (`out_tok` exactly 200, content `''`): qwen3's reasoning used the whole budget before the visible
  answer started. The programs now use `max_tokens=1000` so that `before.py` finishes its answers; the
  price is more time. (LangChain sends the limit as `max_completion_tokens`, which Ollama's endpoint
  ignores, so that `before.py` was never capped.)

The questions are deliberately short-answer ones ("Answer with the number only") so that `before.py`
finishes in a reasonable time on CPU even with qwen3's thinking on; the code-with-tests request in
`openai_sdk/after.py` is the one place where a real function is asked for.

Observed on a Mac (CPU, Ollama; every answer correct in both columns; totals of
each program's table). These were measured with an earlier, smaller table of LLMs; the LLMs chosen
and the numbers will differ on your machine and with the current table:

| example | before: qwen3:8b, thinking on | after: router |
|:--|:--|:--|
| `openai_sdk` (3 questions + code with tests + stream) | 246 s, 11128 B·tok | 14.9 s, 795 B·tok — qwen3:4b / qwen3:1.7b / qwen2.5-coder:3b |
| `langchain` (2 questions + stream) | 111 s, 4280 B·tok | 7.1 s, 584 B·tok — qwen3:8b / llama3.2:3b (priority 8/0/2) |
| `litellm` (2 questions + one at 8/2/0 + stream) | 176 s, 7576 B·tok | 8.2 s, 489 B·tok — qwen3:4b / qwen3:1.7b / llama3.2:3b |

Most of the before-column time is qwen3's hidden reasoning (745 completion tokens to answer "391").

Every `after.py` prints the request id of one call; `orchelio explain <id>` shows why that model was
chosen, `orchelio stats --since 1h` the totals. These examples double as the manual check of
`docs/integrations.md` (they need a running Ollama, so they are not in CI).
