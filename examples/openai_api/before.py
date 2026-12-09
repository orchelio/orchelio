"""Calling a commercial API directly — the usual setup today, and the starting point for someone who
never had Ollama. The program holds the provider's key and names one model for every request.

    OPENAI_API_KEY=sk-... python3 examples/openai_api/before.py
"""

import os
import time

from openai import OpenAI

client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])      # default base URL: https://api.openai.com/v1
MODEL = "gpt-6.1-sol"                                      # your choice, fixed for every request
print(f"before: {MODEL} at api.openai.com, key read by this program")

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
    )
    print(f"[{resp.model}] {time.perf_counter() - t0:.1f}s  {q}")
    print(f"  -> {(resp.choices[0].message.content or '').strip()[:120]!r}")
