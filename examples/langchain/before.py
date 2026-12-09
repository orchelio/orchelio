"""LangChain against Ollama's OpenAI-compatible endpoint (ChatOpenAI). Many people use `ChatOllama` from
langchain-ollama instead; the change to the daemon is the same either way: switch to ChatOpenAI with the
daemon's base_url. Thinking mode for the comparison: see _before.py (default: off, like the daemon)."""

import sys
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _before import extra_body, label, user_text  # noqa: E402
from _metrics import Meter  # noqa: E402

MODEL = "qwen3:8b"                                   # your choice, fixed (Ollama default: thinking on)
llm = ChatOpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama", model=MODEL, max_tokens=1000,
                 temperature=0, extra_body=extra_body())
print(f"before: {MODEL}, {label()}")

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer briefly."),
    ("user", "{question}"),
])
chain = prompt | llm
meter = Meter()

for lbl, q in [("geo", "What is the capital of France? Answer with the city name only."),
               ("math", "What is 17 * 23? Answer with the number only.")]:
    with meter.timed() as t:
        msg = chain.invoke({"question": user_text(q)})
    used = msg.response_metadata.get("model_name")
    usage = msg.response_metadata.get("token_usage") or {}
    meter.add(lbl, used, usage.get("prompt_tokens"), usage.get("completion_tokens"), t["s"])
    print(f"[{used}] {q}\n  -> {msg.content.strip()[:120]!r}")

print("\nstreaming:")
with meter.timed() as t:
    for chunk in chain.stream({"question": user_text("Count from 1 to 5.")}):
        print(chunk.content, end="", flush=True)
print()
meter.add("stream", MODEL, None, None, t["s"])

meter.report()
