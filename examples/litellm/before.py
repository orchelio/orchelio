"""LiteLLM against Ollama's OpenAI-compatible endpoint (the `openai/` provider with Ollama's base URL, so
the request body is the same as the other examples). Thinking mode for the comparison: see _before.py
(default: off, like the router)."""

import sys
from pathlib import Path

from litellm import completion

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _before import extra_body, label, user_text  # noqa: E402
from _metrics import Meter  # noqa: E402

OLLAMA = dict(api_base="http://127.0.0.1:11434/v1", api_key="ollama")
MODEL = "openai/qwen3:8b"                        # your choice, fixed (Ollama default: thinking on)
print(f"before: {MODEL}, {label()}")
meter = Meter()

for lbl, q in [("geo", "What is the capital of France? Answer with the city name only."),
               ("math", "What is 17 * 23? Answer with the number only.")]:
    with meter.timed() as t:
        r = completion(model=MODEL, messages=[{"role": "user", "content": user_text(q)}], max_tokens=1000,
                       temperature=0, extra_body=extra_body(), **OLLAMA)
    meter.add(lbl, r.model, r.usage.prompt_tokens, r.usage.completion_tokens, t["s"])
    print(f"[{r.model}] {q}\n  -> {r.choices[0].message.content.strip()[:120]!r}")

print("\nstreaming:")
with meter.timed() as t:
    for chunk in completion(model=MODEL, stream=True, temperature=0, extra_body=extra_body(), **OLLAMA,
                            messages=[{"role": "user", "content": user_text("Count from 1 to 5.")}]):
        print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
meter.add("stream", MODEL, None, None, t["s"])

meter.report()
