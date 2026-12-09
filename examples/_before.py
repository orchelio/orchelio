"""Shared knob for the `before.py` programs: how to run Ollama's qwen3 without thinking, for a fair
comparison with the router (which always runs routed requests with thinking off, temperature 0).

    BEFORE_THINK=on        Ollama's default (thinking on for qwen3): an unchanged setup
    BEFORE_THINK=off       send `think: false` in the request body
    BEFORE_THINK=nothink   Qwen3's soft switch: append " /no_think" to the user message
Default: on (an unchanged setup). In our runs neither `off` nor `nothink` switched
qwen3's thinking off through the /v1 endpoint (out_tok stayed ~150 for "Paris"); the daemon does it through
Ollama's native /api/chat `think` field, which the OpenAI endpoint does not expose. The knob stays for
newer Ollama versions that may honour the field.
"""

from __future__ import annotations

import os

MODE = os.environ.get("BEFORE_THINK", "on").lower()


def extra_body() -> dict:
    """Extra request fields for OpenAI-style clients."""
    return {"think": False} if MODE == "off" else {}


def user_text(q: str) -> str:
    return f"{q} /no_think" if MODE == "nothink" else q


def label() -> str:
    return {"on": "thinking on (Ollama default)", "off": "think:false in body",
            "nothink": "/no_think soft switch"}.get(MODE, MODE)
