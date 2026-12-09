# orchelio-daemon

The daemon: runs on the user's machine, in front of Ollama and the commercial APIs.

| module | role |
|:--|:--|
| `app.py` | FastAPI: OpenAI-compatible `/v1/chat/completions`, `/v1/route`, `/v1/models`, `/v1/explain`, `/v1/stats`, … |
| `service.py` | loads the brain once, answers `route` and `chat`, keeps the request records; the fallback chain when the cloud does not answer |
| `cloud_client.py` | the daemon's side of the cloud contract: sends text-free features, gets a plan back; the plan cache |
| `executor.py` | runs a plan for real: single LLM / cascades / gates, failover, context guard |
| `backend.py` | Ollama client (chat / stream / logprobs, installed & loaded LLMs, context length), one face over several backends, a fake for tests |
| `commercial.py` | backends for the commercial APIs (OpenAI Responses, OpenAI-compatible, Anthropic Messages) |
| `extract.py` | answer extraction (multiple-choice letter, number, yes / no, code block) |
| `sandbox.py` | runs visible tests against generated code in an isolated subprocess |
| `pool_manager.py` | measured vs installed LLMs, the local part of the `status` report |
| `monitor.py` | runtime health: circuit breaker, observed-speed correction, reload penalty for LLMs not resident, `OLLAMA_NUM_PARALLEL` check |
| `speedcal.py`, `probe.py`, `calibrate.py` | speed of the local LLMs measured on this machine (in the background after start, and on demand) |
| `rules_wizard.py`, `rules_check.py`, `rules_test.py`, `rule_models.py` | `rules init` / `check` / `test`, the presets per tool, LLMs declared in `rules.models` |
| `records.py` | SQLite request records (no prompt text) behind `explain`; `stats` computation incl. the comparison with "always the biggest LLM" |
| `settings.py` | every setting, each an environment variable |
| `cli.py` | the command line — a thin layer over `Service` |

Install for development: `uv sync --all-packages` at the repository root. The console command is declared in
`pyproject.toml` (`[project.scripts]`) and maps to `orchelio_daemon.cli:main`.

## CLI

```
orchelio serve [--host 127.0.0.1 --port 8765 --daemon-api-key ...]
orchelio status                      # Ollama reachable? pool installed vs measured, what to pull, Cloud API Key / quota
orchelio login <Cloud API Key>       # save the Cloud API Key and check it
orchelio providers list | set <provider> | rm <provider>     # your Provider API Keys for the commercial LLMs
orchelio rules [init | check | test "<text>" | presets [name] | update <name>]
orchelio calibrate [--models qwen3:8b,...]
orchelio explain [request_id] [--json]
orchelio tail [-n 20] [-f]
orchelio stats [--since 7d|24h|all] [--json]
orchelio version
```

`explain`, `tail` and `stats` read the records database (`<config-dir>/records.sqlite`, WAL, safe to read
while the daemon runs). Records keep what the daemon decided and what happened (LLMs called, timings,
tokens, decisions, errors), never the prompt or the answer; rows older than `ORCHELIO_RECORDS_KEEP_DAYS` (30) are
pruned. `stats` compares the requests with "the same tokens, always run by the biggest pool LLM": compute
(the pool's cost proxy), time (the speed table) and expected accuracy (the cloud's estimates).

## Settings that matter at runtime (environment variables)

| name | default | meaning |
|:--|:--|:--|
| `ORCHELIO_NUM_CTX` | 4096 | context window sent to Ollama as `options.num_ctx` (Ollama's own default). The context guard uses min(the LLM's maximum, this). Raise it for long inputs; it costs memory |
| `ORCHELIO_FAILURE_THRESHOLD` / `ORCHELIO_COOLDOWN_S` | 2 / 120 | consecutive failures before an LLM is left out of routing, and for how long |
| `ORCHELIO_BACKEND_TIMEOUT_S` | 600 | how long one LLM call may take before it counts as a failure (failover to the next LLM) |
| `ORCHELIO_CONFIG_DIR` | `~/.config/orchelio` (Windows: `%APPDATA%\orchelio`; `XDG_CONFIG_HOME` wins on any OS when set) | `routing_rules.yaml`, keys, embedding cache, calibrated speed tables, records |
| `ORCHELIO_RECORDS_DB` / `ORCHELIO_RECORDS_KEEP_DAYS` | `<config-dir>/records.sqlite` / 30 | where request records go and how long they are kept (0 = forever). No config dir → in memory |
| `ORCHELIO_CALIBRATE_ON_START` | on | measure the local LLMs' speed in the background after start, only while the daemon is idle |
| `OLLAMA_NUM_PARALLEL` (Ollama's) | unset | when ≥ 2, members of parallel plans run concurrently; otherwise one at a time, best first |

The shipped speed table was measured on a reference machine, and another machine's numbers are wrong in
both directions, so it is used only as a shape (LLM A is this many times slower than LLM B). After
start the daemon measures the installed local LLMs itself — the smallest first, one at a time, only
while no request is being served — and writes `speed_latest.csv` to the config dir, which then takes
precedence over the shipped file; `calibrate` does the same on demand. The expected completion length per
(LLM, task) stays the shipped `speed_by_task_latest.csv`: it is a property of the LLM measured on real
task data, not of the machine. `status` prints what is installed vs measured, which missing LLM would
add the most accuracy and where, the context window in use, and which speeds are measured here.

## Keep it running

`orchelio serve` runs in the foreground: Ctrl+C stops it, and so does closing the terminal. Three ways to
keep it up, all sharing the same config dir (keys, rules, records), so you can switch between them:

| way | for | after a reboot |
|:--|:--|:--|
| `nohup orchelio serve > ~/orchelio.log 2>&1 &` | trying it out | gone (run it again) |
| launchd (macOS) / systemd (Linux) | your own machine, with a Python environment | starts by itself |
| Docker compose (`restart: unless-stopped`) | a server, or no Python environment | starts by itself |

macOS — save as `~/Library/LaunchAgents/com.orchelio.daemon.plist`, then
`launchctl load ~/Library/LaunchAgents/com.orchelio.daemon.plist` (`unload` to remove). `which orchelio`
gives the absolute path:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
  <key>Label</key><string>com.orchelio.daemon</string>
  <key>ProgramArguments</key>
  <array><string>/Users/you/.venvs/orchelio/bin/orchelio</string><string>serve</string></array>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>/Users/you/Library/Logs/orchelio.log</string>
  <key>StandardErrorPath</key><string>/Users/you/Library/Logs/orchelio.log</string>
</dict></plist>
```

Linux — save as `~/.config/systemd/user/orchelio.service`, then `systemctl --user enable --now orchelio`
(logs: `journalctl --user -u orchelio -f`; `loginctl enable-linger $USER` once, to keep it running after
you log out):

```ini
[Unit]
Description=Orchelio daemon
After=network.target

[Service]
ExecStart=%h/.venvs/orchelio/bin/orchelio serve
Restart=always

[Install]
WantedBy=default.target
```

Both can carry environment variables (`EnvironmentVariables` / `Environment=`); keys saved in the config
dir need none.

## Docker

The image (repository root `Dockerfile`) is the daemon with the classifier's embedding model baked in
(Python 3.12, ONNX Runtime, no torch), so it starts without downloading anything. It listens on all
interfaces inside the container, so a Daemon API Key is required; give it your Cloud API Key so it can ask the cloud:

```
docker build -t orchelio .
docker run --rm -p 8765:8765 -e ORCHELIO_DAEMON_API_KEY=change-me -e ORCHELIO_CLOUD_API_KEY=ock_... -v orchelio-data:/data orchelio
```

or with compose (`--profile with-ollama` adds an Ollama container; set `ORCHELIO_OLLAMA_URL=http://ollama:11434`
so the daemon talks to it, and pull LLMs into it with `docker compose --profile with-ollama exec ollama
ollama pull qwen3:8b`). Clients use `api_key=<Daemon API Key>`.
`docker run … orchelio status` / `calibrate` / `stats` work the same way (the volume keeps records and
the calibrated speed table).

**Commercial LLMs in a container.** Save your Provider API Key in the volume, then restart the container
(the daemon reads keys at startup):

```
docker exec -i orchelio-daemon-1 orchelio providers set openai --stdin < openai_key.txt
docker restart orchelio-daemon-1
```

**Rules in a container.** `routing_rules.yaml` lives in the volume, and the dialogue of `rules init` is
awkward through `docker exec`, so give the choices as flags — the daemon re-reads the file, no restart:

```
docker exec orchelio-daemon-1 orchelio rules init --preset open-webui --priority balanced --yes
docker exec orchelio-daemon-1 orchelio rules            # what it wrote, and what each route does
```

Worth doing before the first conversation: with no rules, Open WebUI's background requests (chat titles,
tags, follow-up questions) go through AI Routing like anything else — measured on a CPU-only machine, a
title took 23–30 s, while the preset sends it to the smallest installed LLM (2.4 s).

**compose and the two keys.** `docker compose` reads `ORCHELIO_DAEMON_API_KEY` from your environment on
*every* command, `ps` and `logs` and `down` included, so either keep the two keys in a `.env` file next
to `docker-compose.yml` (git-ignored) or inspect the container with plain docker (`docker ps`,
`docker logs orchelio-daemon-1`, `docker stop orchelio-daemon-1`).

## Running against a real Ollama (integration smoke test)

Start the daemon, and run the smoke script from another terminal:

```
orchelio serve
python3 scripts/smoke_ollama.py
```

Per-user files (embedding cache, `routing_rules.yaml`, the cloud's cached plans `plan_cache.json`) go to `~/.config/orchelio/`; set
`ORCHELIO_CONFIG_DIR` to move them.
