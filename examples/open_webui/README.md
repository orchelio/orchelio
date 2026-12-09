# Open WebUI through the router

Open WebUI is the common browser chat UI for Ollama (runs in Docker). It can use any OpenAI-compatible
API next to Ollama; adding the router as one connection makes `orchelio` and the presets appear in the
model picker while the plain Ollama models stay available.

Start it (once):

```
docker run -d -p 3000:8080 --add-host=host.docker.internal:host-gateway -v open-webui:/app/backend/data --name open-webui ghcr.io/open-webui/open-webui:main
```

1. Open http://localhost:3000, create the (local) admin account.
2. Admin settings → **Connections** → OpenAI API → add: URL `http://host.docker.internal:8765/v1`,
   key `local`. Save. (The router must be running on the host: `orchelio serve`.)
3. New chat → model picker → choose `orchelio` (or `orchelio:fast`, …). Ask something; the answer should
   stream, and the daemon's log shows `POST /v1/chat/completions`.
4. `orchelio explain <id>` needs the request id, which Open WebUI does not display; use
   `orchelio stats --since 1h` to see what was used.

Stop / remove: `docker stop open-webui`, `docker rm open-webui`.

What to report: whether the models appeared in the picker, whether the answer streamed, and any error
shown in the UI or in the daemon's log.
