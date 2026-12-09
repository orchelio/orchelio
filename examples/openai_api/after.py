"""The same program through the router. Two lines change — and the provider's key leaves the program.

Once, on the machine that runs the daemon:

    orchelio providers set openai      # the key goes to the daemon (it is what calls OpenAI)
    orchelio login ock_...             # the Cloud API Key, so the cloud can pick the model
    orchelio serve

Then:

    python3 examples/openai_api/after.py        # no OPENAI_API_KEY in the environment any more

The daemon still calls OpenAI with your key and the bill still comes from OpenAI; what changes is that
the model is chosen per request (among the commercial models you have keys for, and any local Ollama
models), and that the key sits in the daemon's config dir instead of in this program.
"""

import time

from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local")   # ~ was → api.openai.com
MODEL = "orchelio"                                                      # ~ was "gpt-6.1-sol"
print(f"after: {MODEL} at 127.0.0.1:8765, the daemon holds the Provider API Key")

QUESTIONS = [
    "What is 17 * 23? Answer with the number only.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Is this review positive or negative? 'The battery died after two days.'",
]

for q in QUESTIONS:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": "You are a concise assistant."},
                  {"role": "user", "content": q}],
        # optional, and left out here so that the diff really is the two lines above:
        # extra_body={"priority": {"quality": 5, "cost": 0, "speed": 5}},   # three integers, sum 10
    )
    # resp.model is now the model that actually answered, and it changes with the question
    print(f"[{resp.model}] {time.perf_counter() - t0:.1f}s  {q}")
    print(f"  -> {(resp.choices[0].message.content or '').strip()[:120]!r}")

print("\n`orchelio explain <request id>` says why each one was chosen; "
      "`orchelio stats` compares the bill against always using the biggest model.")
