"""Declared models (contract §7 `rules.models`, §11.2 `declared`): models that are NOT in the measured
tables, made routable with the user's own quality estimate.

A declared model becomes a pool member for the request: its accuracy is `quality × 10` in every
(category × format) slot, and its mid is its alias. Declaring a model that IS in the tables is an error
(the measurement wins).

**Local vs commercial.** A local
declaration (`provider: ollama`) gets the pool's median cost proxy and speed, because its cost axis is
compute the router scales anyway. A commercial declaration carries `price` in dollars per million
tokens — real money, so it is used as-is (`cost_unit: usd_per_mtok`) and never scaled — plus the
vendor's request shape when that vendor is new to the table. Its speed falls back to the median of the
*commercial* rows (an API's seconds have nothing to do with a local model's).

Used by the daemon (to make the model an eligible candidate, and to call the right vendor) and by the
cloud (where the real statistics are). Accepts either the SDK's `Rules.models` items (objects with
`.ref`, `.quality`, `.price`, …) or plain dicts from the wire (contract §11.2).
"""

from __future__ import annotations

import statistics
from dataclasses import replace
from typing import Any

from .pool import COST_UNIT_RELATIVE, COST_UNIT_USD, Pool
from .utility import STATS_MIN_N


class RuleModelError(ValueError):
    pass


def _median(vals: list[float], default: float) -> float:
    vals = [v for v in vals if v is not None]
    return float(statistics.median(vals)) if vals else default


def _price_of(p: Any) -> dict | None:
    if p is None:
        return None
    if isinstance(p, dict):
        return {"input": float(p["input"]), "output": float(p["output"])}
    return {"input": float(p.input), "output": float(p.output)}


def as_dicts(models: Any, *, provider: str | None = None) -> list[dict]:
    """Normalise SDK objects / dicts to the wire shape of contract §11.2.

    `{"id", "quality", "context_window", "provider", "price": {"input", "output"} | None,
      "backend", "base_url"}`. `provider` filters to one vendor when given (the daemon uses it to ask
    "which of these are local?"); by default every declaration is returned.
    """
    out = []
    for m in models or []:
        if isinstance(m, dict):
            row = {"id": str(m["id"]), "quality": float(m["quality"]),
                   "context_window": m.get("context_window"),
                   "provider": str(m.get("provider") or "ollama"),
                   "price": _price_of(m.get("price")),
                   "backend": m.get("backend"), "base_url": m.get("base_url")}
        else:
            ref = getattr(m, "ref", None)
            row = {"id": str(ref.model if ref is not None else m.id), "quality": float(m.quality),
                   "context_window": getattr(m, "context_window", None),
                   "provider": str(getattr(ref, "provider", "ollama") if ref is not None else "ollama"),
                   "price": _price_of(getattr(m, "price", None)),
                   "backend": getattr(m, "backend", None), "base_url": getattr(m, "base_url", None)}
        if provider is not None and row["provider"] != provider:
            continue
        out.append(row)
    return out


def is_local(row: dict) -> bool:
    return str(row.get("provider") or "ollama") == "ollama"


def declared_from_rules(rules: Any, *, provider: str | None = None) -> list[dict]:
    return as_dicts(getattr(rules, "models", None) or [], provider=provider)


def pool_with_declared(pool: Pool, models: Any, *, provider: str | None = None) -> Pool:
    """Pool + the declared models (no-op when there are none)."""
    items = as_dicts(models, provider=provider)
    if not items:
        return pool
    meta = dict(pool.meta_by_mid)
    stats = {cat: dict(s) for cat, s in pool.stats.items()}
    by_fmt = {cat: {fmt: dict(s) for fmt, s in fmts.items()} for cat, fmts in pool.stats_by_format.items()}
    speed = dict(pool.speed_by_name)
    local_meta = [m for m in pool.meta_by_mid.values() if str(m.get("provider") or "ollama") == "ollama"]
    api_meta = [m for m in pool.meta_by_mid.values() if str(m.get("provider") or "ollama") != "ollama"]
    cost_in = _median([m["cost_input"] for m in (local_meta or pool.meta_by_mid.values())], 0.02)
    cost_out = _median([m["cost_output"] for m in (local_meta or pool.meta_by_mid.values())], 0.1)

    def _med_speed(metas: list[dict]) -> dict:
        rows = [pool.speed_by_name.get(m["name"]) for m in metas]
        rows = [r for r in rows if r]
        return {k: _median([r.get(k) for r in rows], d)
                for k, d in (("sec_per_in_token", 0.005), ("sec_per_out_token", 0.05))}

    med_local = _med_speed(local_meta) if local_meta else _med_speed(list(pool.meta_by_mid.values()))
    med_api = _med_speed(api_meta) if api_meta else med_local
    for m in items:
        alias = m["id"]
        if pool.mid_of_alias(alias) is not None:
            raise RuleModelError(f"rules.models: {alias!r} is in the measured DB; remove it from `models` "
                                 "(measured accuracy is used)")
        mid = alias
        local = is_local(m)
        price = m.get("price")
        if not local and not price:
            raise RuleModelError(f"rules.models: {alias!r} is not local, so it needs `price` "
                                 "{input, output} in USD per 1M tokens")
        meta[mid] = {"name": alias, "alias": alias,
                     "cost_input": cost_in if local else float(price["input"]),
                     "cost_output": cost_out if local else float(price["output"]),
                     "cost_unit": COST_UNIT_RELATIVE if local else COST_UNIT_USD,
                     "provider": "ollama" if local else str(m["provider"]),
                     "backend": None if local else m.get("backend"),
                     "base_url": None if local else m.get("base_url"),
                     "context_window": m.get("context_window"),
                     # no commercial API returns per-token logprobs, so a declared one cannot be a
                     # confidence-gate member either (the gate is offered only when some model can)
                     "logprobs": bool(local),
                     "max_wq": None, "declared": True, "quality": m["quality"]}
        acc = {"accuracy": float(m["quality"]) * 10.0, "count": STATS_MIN_N}
        for cat in stats:
            stats[cat][mid] = dict(acc)
        for cat in by_fmt:
            for fmt in by_fmt[cat]:
                by_fmt[cat][fmt][mid] = dict(acc)
        speed[alias] = dict(med_local if local else med_api)
    return replace(pool, meta_by_mid=meta, stats=stats, stats_by_format=by_fmt, speed_by_name=speed)


def context_overrides(models: Any, *, provider: str | None = None) -> dict[str, int]:
    """mid → context_window for declared models that say so (the executor's context guard uses it)."""
    return {m["id"]: int(m["context_window"]) for m in as_dicts(models, provider=provider)
            if m.get("context_window")}
