"""The same program through the daemon: LiteLLM's generic OpenAI provider (`openai/<model>`) with the
daemon's `api_base`. The priority goes in the model name (preset or q/c/s) or as an extra body field."""

import sys
from pathlib import Path

from litellm import completion

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _metrics import Meter  # noqa: E402

ROUTER = dict(api_base="http://127.0.0.1:8765/v1", api_key="local")   # + the router
MODEL = "openai/orchelio:balanced"                                    # ~ was "openai/qwen3:8b"
meter = Meter()

for label, q in [("geo", "What is the capital of France? Answer with the city name only."),
                 ("math", "What is 17 * 23? Answer with the number only.")]:
    with meter.timed() as t:
        r = completion(model=MODEL, messages=[{"role": "user", "content": q}], max_tokens=1000, **ROUTER)
    meter.add(label, r.model, r.usage.prompt_tokens, r.usage.completion_tokens, t["s"])
    print(f"[{r.model}] {q}\n  -> {r.choices[0].message.content.strip()[:120]!r}")
print(f"request id of the last call: {r.id.replace('chatcmpl-', 'req_')}")

# explicit priority instead of a preset (LiteLLM forwards unknown params with extra_body)
with meter.timed() as t:
    r = completion(model="openai/orchelio",
                   messages=[{"role": "user",
                              "content": "What is 12 * 12 + 1? Answer with the number only."}],
                   extra_body={"priority": {"quality": 8, "cost": 2, "speed": 0}}, **ROUTER)
meter.add("math q8c2", r.model, r.usage.prompt_tokens, r.usage.completion_tokens, t["s"])
print(f"[{r.model}] 12 * 12 + 1 -> {r.choices[0].message.content.strip()[:60]!r}")

print("\nstreaming:")
with meter.timed() as t:
    for chunk in completion(model="openai/orchelio:fast", stream=True, **ROUTER,
                            messages=[{"role": "user", "content": "Count from 1 to 5."}]):
        print(chunk.choices[0].delta.content or "", end="", flush=True)
print()
meter.add("stream :fast", "orchelio:fast", None, None, t["s"])

meter.report()
