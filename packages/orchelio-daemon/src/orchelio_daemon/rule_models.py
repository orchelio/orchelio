"""`rules.models` (contract §7) — thin layer over orchelio_core.declared (the merge with the real
statistics happens on the cloud; here the declared model only becomes an eligible candidate).

Declarations are not limited to Ollama. A commercial declaration (a model a vendor
has just released, say) carries its price and, when its vendor is new to the table, the request shape;
the daemon has to know about it in three places — eligibility, the vendor backend, and the alias →
provider lookup.
"""

from __future__ import annotations

from typing import Any

from orchelio_core.declared import RuleModelError, as_dicts, is_local, pool_with_declared
from orchelio_core.declared import context_overrides as _context_overrides
from orchelio_core.pool import Pool

__all__ = ["RuleModelError", "commercial_rows", "context_overrides", "declared", "declared_dicts",
           "local_aliases", "pool_with_rule_models"]


def declared(rules: Any) -> list[Any]:
    return list(getattr(rules, "models", None) or [])


def declared_dicts(rules: Any, *, provider: str | None = None) -> list[dict]:
    return as_dicts(declared(rules), provider=provider)


def local_aliases(rules: Any) -> set[str]:
    """Declared models that must be installed in Ollama to be usable."""
    return {r["id"] for r in declared_dicts(rules) if is_local(r)}


def commercial_rows(rules: Any) -> dict[str, dict]:
    """{alias: pool-shaped meta} for the declared commercial models, so that the vendor backends and
    the alias → provider lookup see them the same way they see a measured row."""
    out: dict[str, dict] = {}
    for r in declared_dicts(rules):
        if is_local(r):
            continue
        price = r.get("price") or {}
        out[r["id"]] = {"name": r["id"], "alias": r["id"], "provider": r["provider"],
                        "backend": r.get("backend"), "base_url": r.get("base_url"),
                        "cost_input": float(price.get("input", 0.0)),
                        "cost_output": float(price.get("output", 0.0)),
                        "cost_unit": "usd_per_mtok", "context_window": r.get("context_window"),
                        "logprobs": False, "declared": True, "quality": r["quality"]}
    return out


def pool_with_rule_models(pool: Pool, rules: Any, *, provider: str | None = None) -> Pool:
    return pool_with_declared(pool, declared(rules), provider=provider)


def context_overrides(rules: Any) -> dict[str, int]:
    return _context_overrides(declared(rules))
