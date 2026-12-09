"""The same chain through the router: base_url and model changed; `extra_body` carries the priority
(optional — `model="orchelio:balanced"` works without it). `response_metadata["model_name"]` is the model
that actually answered."""

import sys
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _metrics import Meter  # noqa: E402

llm = ChatOpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local",         # ~ was :11434/v1
                 model="orchelio", max_tokens=1000,                              # ~ was "qwen3:8b"
                 extra_body={"priority": {"quality": 8, "cost": 0, "speed": 2}})  # + optional

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer briefly."),
    ("user", "{question}"),
])
chain = prompt | llm
meter = Meter()

for label, q in [("geo", "What is the capital of France? Answer with the city name only."),
                 ("math", "What is 17 * 23? Answer with the number only.")]:
    with meter.timed() as t:
        msg = chain.invoke({"question": q})
    used = msg.response_metadata.get("model_name")
    usage = msg.response_metadata.get("token_usage") or {}
    meter.add(label, used, usage.get("prompt_tokens"), usage.get("completion_tokens"), t["s"])
    print(f"[{used}] {q}\n  -> {msg.content.strip()[:120]!r}")
rid = str(msg.response_metadata.get("id") or "").replace("chatcmpl-", "req_")
print(f"request id of the last call: {rid or '(not exposed by this LangChain version)'}")

print("\nstreaming:")
fast = ChatOpenAI(base_url="http://127.0.0.1:8765/v1", api_key="local", model="orchelio:fast")
with meter.timed() as t:
    for chunk in (prompt | fast).stream({"question": "Count from 1 to 5."}):
        print(chunk.content, end="", flush=True)
print()
meter.add("stream :fast", "orchelio:fast", None, None, t["s"])

meter.report()
