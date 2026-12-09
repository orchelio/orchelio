# Aider through the router

Aider is a terminal pair programmer: you describe a change, it edits the files in your git repository.
It talks to models through LiteLLM, so the router is an `openai/` model with a custom base URL.

Before (Aider's own Ollama provider):

```
aider --model ollama/qwen3:8b
```

After (through the router; the priority is part of the model name):

```
export OPENAI_API_BASE=http://127.0.0.1:8765/v1
export OPENAI_API_KEY=local
aider --model openai/orchelio:quality
```

Install Aider in its own environment, never into the daemon's Python environment (its dependencies —
anyio, typing_extensions, huggingface-hub, … — can be newer than the daemon's and break it):

```
uv tool install aider-chat        # or: pipx install aider-chat
```

A quick check in a scratch repository:

```
mkdir -p /tmp/aider-test && cd /tmp/aider-test && git init -q
OPENAI_API_BASE=http://127.0.0.1:8765/v1 OPENAI_API_KEY=local aider --model openai/orchelio:quality --no-auto-commits --yes-always
```

Then type `Create hello.py that prints "hello"` and check that `hello.py` appears; `/exit` to leave.
Aider warns that it has no metadata (context window, cost) for an unknown model name; that is expected
and harmless. Editing works best with `orchelio:quality` (the strongest measured model); `orchelio:q8c2s0`
lets the router try a small coder first when it can verify the result.
