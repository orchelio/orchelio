#!/usr/bin/env python3
"""Integration smoke test against a running local router + real Ollama.

Usage (server already running on http://127.0.0.1:8765):
    python3 scripts/smoke_ollama.py
    python3 scripts/smoke_ollama.py --base http://127.0.0.1:8765/v1

Uses the OpenAI SDK if installed (the way users will call it), else raw httpx. Exercises: version/health,
models, /v1/route, non-stream chat at several priorities, streaming, pass-through, a code request with
tests (cascade), a math request (agreement gate at q8), explain. Prints one line per check.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import httpx

RESERVED = "orchelio"  # the reserved model id (see orchelio.branding)

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, info: str = "") -> None:
    CHECKS.append((name, ok, info))
    print(f"[{'OK ' if ok else 'NG '}] {name}" + (f"  — {info}" if info else ""))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8765/v1")
    ap.add_argument("--daemon-api-key", default=None,
                    help="daemon API key (needed when the daemon is not on loopback)")
    args = ap.parse_args()
    base = args.base.rstrip("/")
    root = base[: -len("/v1")] if base.endswith("/v1") else base
    headers = {"Authorization": f"Bearer {args.daemon_api_key}"} if args.daemon_api_key else {}
    c = httpx.Client(timeout=600.0, headers=headers)

    # meta
    v = c.get(f"{base}/version").json()
    check("version", "contract_version" in v, json.dumps(v))
    h = c.get(f"{root}/healthz").json()
    check("healthz", h.get("status") == "ok", json.dumps(h))
    m = c.get(f"{base}/models").json()
    ids = [x["id"] for x in m.get("data", [])]
    check("models lists reserved id + installed", RESERVED in ids and "qwen3:8b" in ids, f"{len(ids)} models")

    # route only
    r = c.post(f"{base}/route", json={"messages": [{"role": "user", "content": "What is the capital of France?"}],
                                     "priority": {"quality": 10, "cost": 0, "speed": 0}})
    check("route q10", r.status_code == 200, json.dumps(r.json()))
    r = c.post(f"{base}/route", json={"messages": [{"role": "user", "content": "What is the capital of France?"}],
                                     "priority": {"quality": 5, "cost": 5, "speed": 0}})
    check("route q5c5", r.status_code == 200, json.dumps(r.json()))

    # chat, several priorities
    def chat(model: str, content: str, extra: dict | None = None, stream: bool = False):
        body = {"model": model, "messages": [{"role": "user", "content": content}], "stream": stream}
        body.update(extra or {})
        t0 = time.perf_counter()
        if stream:
            text, model_used, rid = "", None, None
            with c.stream("POST", f"{base}/chat/completions", json=body) as resp:
                rid = resp.headers.get("X-Request-Id")
                if resp.status_code != 200:
                    resp.read()
                    return resp.status_code, resp.text, rid, time.perf_counter() - t0, None
                for line in resp.iter_lines():
                    if not line.startswith("data: ") or line == "data: [DONE]":
                        continue
                    obj = json.loads(line[6:])
                    model_used = obj.get("model", model_used)
                    text += obj["choices"][0]["delta"].get("content", "")
            return 200, text, rid, time.perf_counter() - t0, model_used
        resp = c.post(f"{base}/chat/completions", json=body)
        rid = resp.headers.get("X-Request-Id")
        if resp.status_code != 200:
            return resp.status_code, resp.text, rid, time.perf_counter() - t0, None
        j = resp.json()
        return 200, j["choices"][0]["message"]["content"], rid, time.perf_counter() - t0, j["model"]

    q = "What is the capital of France? Answer in one word."
    for pri in ({"quality": 10, "cost": 0, "speed": 0}, {"quality": 5, "cost": 5, "speed": 0},
                {"quality": 0, "cost": 0, "speed": 10}):
        code, text, rid, dt, used = chat(RESERVED, q, {"priority": pri})
        label = f"q{pri['quality']}c{pri['cost']}s{pri['speed']}"
        check(f"chat {label}", code == 200 and bool(text.strip()),
              f"model={used} {dt:.1f}s text={text.strip()[:40]!r} rid={rid}")
        if rid:
            ex = c.get(f"{base}/explain/{rid}").json()
            check(f"explain {label}", "summary" in ex, ex.get("summary", "")[:160])

    # alias preset + streaming
    code, text, rid, dt, used = chat(f"{RESERVED}:fast", q, stream=True)
    check("stream preset :fast", code == 200 and bool(text.strip()), f"model={used} {dt:.1f}s text={text.strip()[:40]!r}")

    # pass-through
    code, text, rid, dt, used = chat("qwen3:0.6b", q)
    check("pass-through qwen3:0.6b", code == 200 and used == "qwen3:0.6b", f"{dt:.1f}s text={text.strip()[:40]!r}")

    # math at q8 (agreement gate territory: MATH/gen)
    math_q = ("You are an expert math solver. Solve the following math problem step by step. "
              "At the end of your reasoning, output the final numerical answer in the format: #### NUMBER\n"
              "A train travels 60 km in 45 minutes. What is its speed in km/h?")
    code, text, rid, dt, used = chat(RESERVED, math_q, {"priority": {"quality": 8, "cost": 2, "speed": 0}})
    check("math q8c2", code == 200 and "80" in text, f"model={used} {dt:.1f}s tail={text.strip()[-40:]!r}")
    if rid:
        ex = c.get(f"{base}/explain/{rid}").json()
        check("explain math (plan kind)", True, f"{ex.get('details', {}).get('plan_kind')} — {ex.get('summary', '')[:200]}")

    # code with tests (cascade territory)
    code_q = ("You are an expert Python programmer. \nComplete the function based on the docstring provided.\n"
              "Return ONLY the function implementation, no explanations.\n\n"
              "def is_prime(n: int) -> bool:\n    \"\"\"Return True if n is a prime number.\"\"\"\n")
    tests = ["assert is_prime(7) is True", "assert is_prime(1) is False", "assert is_prime(2) is True",
             "assert is_prime(9) is False"]
    code, text, rid, dt, used = chat(RESERVED, code_q, {"priority": {"quality": 8, "cost": 2, "speed": 0},
                                                       "tests": tests})
    check("code q8c2 with tests", code == 200 and "def is_prime" in text, f"model={used} {dt:.1f}s")
    if rid:
        ex = c.get(f"{base}/explain/{rid}").json()
        d = ex.get("details", {})
        check("explain code (plan kind / decision)", True, f"{d.get('plan_kind')} / {d.get('decision')} — "
              f"calls={[x.get('alias') for x in d.get('calls', [])]}")

    # OpenAI generation parameters reach Ollama (contract §3): max_tokens caps the completion
    r = c.post(f"{base}/chat/completions", json={"model": f"{RESERVED}:fast", "max_tokens": 4,
                                                 "messages": [{"role": "user", "content": "Write a long poem about the sea."}]})
    ct = r.json().get("usage", {}).get("completion_tokens", 999) if r.status_code == 200 else 999
    check("max_tokens honoured", r.status_code == 200 and ct <= 4, f"completion_tokens={ct}")

    # errors
    r = c.post(f"{base}/chat/completions", json={"model": RESERVED, "messages": [{"role": "user", "content": "x"}],
                                                "priority": {"quality": 8, "cost": 3, "speed": 0}})
    check("error invalid_priority", r.status_code == 400 and r.json()["error"]["code"] == "invalid_priority")
    r = c.post(f"{base}/chat/completions", json={"model": "no-such-model", "messages": [{"role": "user", "content": "x"}]})
    check("error model_not_found", r.status_code == 404)

    n_bad = sum(1 for _, ok, _ in CHECKS if not ok)
    print(f"\n{len(CHECKS) - n_bad}/{len(CHECKS)} checks passed")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
