"""OpenAI Python SDK against Ollama's own OpenAI-compatible endpoint — the usual setup today.
You pick the model yourself, for every request. Thinking mode for the comparison: see _before.py
(BEFORE_THINK=on|off|nothink; default off, matching how the daemon runs a routed request)."""

import sys
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _before import extra_body, label, user_text  # noqa: E402
from _metrics import Meter  # noqa: E402

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")
MODEL = "qwen3:8b"                                   # your choice, fixed (Ollama default: thinking on)
print(f"before: {MODEL}, {label()}")

QUESTIONS = [
    ("geo", "What is the capital of France? Answer with the city name only."),
    ("math", "What is 17 * 23? Answer with the number only."),
    ("code", "Write a Python one-liner that squares x. Return only the code."),
]
meter = Meter()

for lbl, q in QUESTIONS:
    with meter.timed() as t:
        resp = client.chat.completions.create(model=MODEL, max_tokens=1000, temperature=0,
                                              messages=[{"role": "user", "content": user_text(q)}],
                                              extra_body=extra_body())
    meter.add(lbl, resp.model, resp.usage.prompt_tokens, resp.usage.completion_tokens, t["s"])
    print(f"[{resp.model}] {q}\n  -> {resp.choices[0].message.content.strip()[:120]!r}")

print("\nstreaming:")
with meter.timed() as t:
    for chunk in client.chat.completions.create(
            model=MODEL, stream=True, temperature=0, extra_body=extra_body(),
            messages=[{"role": "user", "content": user_text("Count from 1 to 5.")}]):
        print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
meter.add("stream", MODEL, None, None, t["s"])

meter.report()
