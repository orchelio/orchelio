"""The same program through the router. Two lines changed (base_url, model); the router picks a model per
request from measured results and your priority. `resp.model` tells you which one answered."""

import sys
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _metrics import Meter  # noqa: E402

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")     # ~ was :11434/v1
MODEL = "orchelio"                                                         # ~ was "qwen3:8b"

QUESTIONS = [
    ("geo", "What is the capital of France? Answer with the city name only."),
    ("math", "What is 17 * 23? Answer with the number only."),
    ("code", "Write a Python one-liner that squares x. Return only the code."),
]
meter = Meter()

for label, q in QUESTIONS:
    with meter.timed() as t:
        resp = client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": q}], max_tokens=1000,
            extra_body={"priority": {"quality": 4, "cost": 3, "speed": 3}},      # + optional: the priority
        )
    meter.add(label, resp.model, resp.usage.prompt_tokens, resp.usage.completion_tokens, t["s"])
    print(f"[{resp.model}] {q}\n  -> {resp.choices[0].message.content.strip()[:120]!r}")

# a preset in the model name instead of numbers; visible tests let the router try a small coder first
with meter.timed() as t:
    resp = client.chat.completions.create(
        model="orchelio:q8c2s0",
        messages=[{"role": "user",
                   "content": "Write a Python function is_prime(n) -> bool. Return only the code."}],
        extra_body={"tests": ["assert is_prime(7) is True", "assert is_prime(1) is False"]},
    )
meter.add("code+tests q8c2", resp.model, resp.usage.prompt_tokens, resp.usage.completion_tokens, t["s"])
print(f"[{resp.model}] code with tests -> request id {resp.id.replace('chatcmpl-', 'req_')}")

print("\nstreaming:")
with meter.timed() as t:
    for chunk in client.chat.completions.create(model="orchelio:fast", stream=True,
                                                messages=[{"role": "user", "content": "Count from 1 to 5."}]):
        print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
meter.add("stream :fast", "orchelio:fast", None, None, t["s"])

meter.report()
print("(compute for a cascade / gate is attributed to the answering model; "
      "`orchelio stats` counts every call)")
