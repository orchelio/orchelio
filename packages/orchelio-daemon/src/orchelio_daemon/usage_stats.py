"""Usage statistics (contract §11.10): what the daemon reports about how it is used.

Only a daemon with a Cloud API Key reports, and the setting `<ENV_PREFIX>USAGE_STATS=off` stops it.
A report is a list of sums: one line per (UTC day, way of routing, model, category, format, kind of
client), with counts, token totals and time totals. It never contains one request, a time of day, a
request id, a rule, or any name the user made up — a model outside the cloud's tables and a client
outside `CLIENTS` are both reported as "other". The records themselves never hold prompt or answer
text, so nothing of it can be in a report.

This module is the whole definition of what is sent: `fold` builds the items, and nothing else adds
to them.
"""

from __future__ import annotations

import os
import platform
import re
import time
from pathlib import Path

from orchelio_core.pool import Pool

from .records import Record

ROUTINGS = ("ai", "rules", "direct", "default")
OTHER = "other"
NONE = "none"          # a request that failed before any model was chosen

# The kinds of client a request is counted under, recognised from the start of its User-Agent header.
# The header itself is never stored or sent: only one of these names, or "other" / "unknown".
_CLIENT_PATTERNS: tuple[tuple[str, str], ...] = (
    ("open-webui", r"open[-_ ]?webui"),
    ("continue", r"\bcontinue"),
    ("aider", r"\baider"),
    ("cline", r"\bcline|\broo[-_ ]?c"),
    ("litellm", r"litellm"),
    ("langchain", r"langchain"),
    ("llamaindex", r"llama[-_ ]?index"),
    ("openai-python", r"openai/python|openai-python"),
    ("openai-node", r"openai/js|openai-node"),
    ("openai-sdk", r"\bopenai"),
    ("curl", r"^curl/"),
    ("python", r"python-requests|python-httpx|aiohttp|python-urllib"),
    ("node", r"\bnode|undici|axios|got \("),
    ("go", r"go-http-client"),
    ("browser", r"^mozilla/"),
)
CLIENTS = tuple(name for name, _ in _CLIENT_PATTERNS) + (OTHER, "unknown")
_COMPILED = tuple((name, re.compile(pat)) for name, pat in _CLIENT_PATTERNS)


def client_family(user_agent: str | None) -> str:
    """One of `CLIENTS` for a User-Agent header. Nothing of the header survives but that name."""
    ua = (user_agent or "").strip().lower()
    if not ua:
        return "unknown"
    for name, pat in _COMPILED:
        if pat.search(ua):
            return name
    return OTHER


def install_kind() -> str:
    """`docker` inside a container, else `pip` (any install into a Python environment)."""
    # `container` (lower case) is the name container runtimes other than Docker set
    if Path("/.dockerenv").exists() or os.environ.get("container"):  # noqa: SIM112
        return "docker"
    return "pip"


def python_version() -> str:
    major, minor = platform.python_version_tuple()[:2]
    return f"{major}.{minor}"


def routing_of(rec: Record) -> str:
    """How the model of a request was chosen: `direct` (the request named it), `ai` (AI Routing: a
    plan from the cloud, or a cached one), `rules` (a rule's fixed model) or `default` (no selection:
    the cheapest model, or `fallback`)."""
    if not rec.routed:
        return "direct"
    if rec.plan_source in ("cloud", "cache"):
        return "ai"
    if rec.plan_source == "static":
        return "rules"
    return "default"


def _failed_over(rec: Record) -> bool:
    return "failover" in (rec.decision or "") or any("failed" in t for t in rec.trace)


def fold(records: list[Record], pool: Pool) -> list[dict]:
    """The report items for `records`: sums per (day, routing, provider, model, category, format,
    client). A model that is not in the cloud's table is `other` — its name is the user's own."""
    by_alias = {str(m.get("alias")): m for m in pool.meta_by_mid.values()}
    items: dict[tuple, dict] = {}
    for r in records:
        meta = by_alias.get(r.alias or "")
        if meta is not None:
            provider, model = str(meta.get("provider") or "ollama"), str(meta["alias"])
        elif r.alias:
            provider, model = OTHER, OTHER
        else:
            provider, model = NONE, NONE
        client = r.client if r.client in CLIENTS else "unknown"
        key = (time.strftime("%Y-%m-%d", time.gmtime(r.created)), routing_of(r), provider, model,
               r.category, r.format, client)
        it = items.get(key)
        if it is None:
            it = items[key] = {
                "day": key[0], "routing": key[1], "provider": provider, "model": model,
                "category": r.category, "format": r.format, "client": client,
                "n": 0, "errors": 0, "failovers": 0, "streamed": 0, "tokens_in": 0, "tokens_out": 0,
                "total_ms": 0.0, "router_ms": 0.0, "ttft_ms": 0.0, "ttft_n": 0}
        it["n"] += 1
        it["streamed"] += 1 if r.streamed else 0
        it["router_ms"] += max(0.0, float(r.router_ms or 0.0))
        if r.error:
            it["errors"] += 1
            continue
        it["failovers"] += 1 if _failed_over(r) else 0
        it["tokens_in"] += r.prompt_tokens
        it["tokens_out"] += r.completion_tokens
        it["total_ms"] += max(0.0, float(r.total_ms or 0.0))
        if r.ttft_ms is not None and r.ttft_ms >= 0:
            it["ttft_ms"] += float(r.ttft_ms)
            it["ttft_n"] += 1
    for it in items.values():
        for k in ("total_ms", "router_ms", "ttft_ms"):
            it[k] = round(it[k], 1)
    return list(items.values())


def version_tuple(text: str | None) -> tuple[int, ...] | None:
    """`1.2.3` → (1, 2, 3). None for anything that is not plain dotted numbers (a development build,
    a pre-release): such a version is never compared."""
    if not text or not re.fullmatch(r"\d+(\.\d+){0,3}", text.strip()):
        return None
    return tuple(int(p) for p in text.strip().split("."))


def newer_version(current: str | None, latest: str | None) -> str | None:
    """`latest` when it is a later release than `current`, else None."""
    a, b = version_tuple(current), version_tuple(latest)
    if a is None or b is None:
        return None
    n = max(len(a), len(b))
    return latest.strip() if b + (0,) * (n - len(b)) > a + (0,) * (n - len(a)) else None
