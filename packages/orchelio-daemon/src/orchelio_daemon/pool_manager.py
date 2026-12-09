"""Pool management: what is installed vs measured, what the user would gain by adding a model, and the
local part of the `status` report.

Three sets of models:
  measured   in the pool's table (models.json from the cloud, §11.4)   → routing candidates when installed
  installed  in the backend (`ollama list`)                            → pass-through targets
  installed ∩ measured                                                  → the routing pool for this machine
A measured model marked `routing: false` is the exception: it answers by name and is never chosen, so
the report counts it apart from the routing pool.
Installed-but-unmeasured models (deepseek-r1, gemma3:12b, …) can be called by name but are never chosen
by AI Routing unless the user registers them in routing_rules.yaml with a quality estimate.

"Worth adding" (gains) needs the statistics: the cloud computes them (`models?installed=…`) and the
service passes them in as `suggestions`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from orchelio.branding import PACKAGE_NAME
from orchelio_core.pool import Pool, routable_mids
from orchelio_core.suggest import ModelGain

from .backend import Backend, BackendError, ModelInfo

OLLAMA_DEFAULT_NUM_CTX = 4096   # Ollama's default context window unless num_ctx is raised (`ollama ps`)
# Ollama's `think` request field (thinking off for qwen3 = the measured condition) exists since 0.9.0.
# Older servers ignore it: routed qwen3 answers then reason at length and take many times longer.
OLLAMA_MIN_VERSION_THINK = (0, 9, 0)


def parse_version(v: str) -> tuple[int, ...] | None:
    m = re.match(r"(\d+)\.(\d+)(?:\.(\d+))?", v or "")
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0)) if m else None


def pool_version_from_models_json(path: Path | str) -> str | None:
    try:
        with open(path) as f:
            v = json.load(f).get("version")
        return str(v) if v not in (None, "") else None
    except (OSError, ValueError):
        return None


@dataclass
class PoolStatus:
    measured: list[str]              # mids in the table
    installed_aliases: list[str]     # everything the backend has
    active: list[str]                # mids: measured ∩ installed (routing pool)
    missing: list[str]               # mids: measured but not installed
    unmeasured_aliases: list[str]    # installed but not in the table (pass-through only)
    gains: list[ModelGain]           # for `missing`, sorted by best_gain_pt desc
    loaded_aliases: list[str] = field(default_factory=list)
    context: dict[str, int | None] = field(default_factory=dict)   # alias → the model's maximum context
    backend_reachable: bool = True
    backend_error: str | None = None
    backend_version: str = "unknown"


def inspect(pool: Pool, backend: Backend, *, with_context: bool = True,
            suggestions: list[ModelGain] | None = None, gains_fn=None) -> PoolStatus:
    """`suggestions` are the cloud's "worth adding" list (contract §11.4). Computing them needs the
    statistics, which are not on this machine; `gains_fn(pool, active, missing)` is a local stand-in
    for tests, and without either the list is empty."""
    measured = list(pool.model_ids)
    try:
        installed = list(backend.list_models())
        reachable, err = True, None
    except BackendError as e:
        return PoolStatus(measured=measured, installed_aliases=[], active=[], missing=measured,
                          unmeasured_aliases=[], gains=[], backend_reachable=False, backend_error=str(e))
    inst = set(installed)
    active = [m for m in measured if pool.alias_of(m) in inst]
    missing = [m for m in measured if pool.alias_of(m) not in inst]
    measured_aliases = {pool.alias_of(m) for m in measured}
    unmeasured = [a for a in installed if a not in measured_aliases]
    try:
        loaded = list(backend.loaded_models())
    except BackendError:
        loaded = []
    try:
        version = backend.version()
    except (BackendError, NotImplementedError):
        version = "unknown"
    context: dict[str, int | None] = {}
    if with_context:
        for m in active:
            a = pool.alias_of(m)
            try:
                info: ModelInfo = backend.model_info(a)
                context[a] = info.context_length
            except BackendError:
                context[a] = None
    if suggestions is not None:
        gains = suggestions
    elif gains_fn is not None:
        gains = gains_fn(pool, active, missing)
    else:
        gains = []
    return PoolStatus(measured=measured, installed_aliases=installed, active=active, missing=missing,
                      unmeasured_aliases=unmeasured, gains=gains,
                      loaded_aliases=loaded, context=context, backend_reachable=reachable, backend_error=err,
                      backend_version=version)


def doctor_report(status: PoolStatus, pool: Pool, *, artifacts: dict[str, bool] | None = None,
                  brain_available: bool | None = None, num_ctx: int | None = None, top_gains: int = 3,
                  classifier_note: str | None = None) -> str:
    """Plain-text report: the local part of `status`."""
    lines: list[str] = []
    if not status.backend_reachable:
        lines.append(f"Backend: NOT reachable ({status.backend_error}). Is Ollama running?")
        return "\n".join(lines)
    lines.append(f"Backend: reachable (Ollama {status.backend_version}), {len(status.installed_aliases)} "
                 f"models installed, {len(status.loaded_aliases)} loaded now"
                 + (f" ({', '.join(status.loaded_aliases)})" if status.loaded_aliases else ""))
    ver = parse_version(status.backend_version)
    if ver is None:
        lines.append("  Ollama version unknown: cannot confirm that the `think` field is supported "
                     f"(needs {'.'.join(map(str, OLLAMA_MIN_VERSION_THINK))}+)")
    elif ver < OLLAMA_MIN_VERSION_THINK:
        lines.append(f"  Ollama {status.backend_version} predates the `think` field "
                     f"({'.'.join(map(str, OLLAMA_MIN_VERSION_THINK))}+): qwen3 models will reason at length "
                     "on routed requests (slow). Upgrade Ollama.")
    # The routing pool is what AI Routing chooses among. A measured model marked `routing: false`
    # (contract §11.4) answers when a request or a rule names it and is never chosen, so it is not
    # counted here and has a line of its own below.
    auto = set(routable_mids(pool, status.measured))
    active = [m for m in status.active if m in auto]
    missing = [m for m in status.missing if m in auto]
    by_name = [m for m in status.measured if m not in auto]
    lines.append(f"Routing pool: {len(active)}/{len(auto)} measured models installed"
                 + (f" — {', '.join(pool.alias_of(m) for m in active)}" if active else ""))
    if missing:
        lines.append(f"Not installed (measured): {', '.join(pool.alias_of(m) for m in missing)}")
    if by_name:
        lines.append("Usable by name, not chosen by AI Routing: "
                     + ", ".join(pool.alias_of(m) for m in by_name))
    if status.gains:
        lines.append("Worth adding:")
        for g in status.gains[:top_gains]:
            vs = f" over {g.beats}" if g.beats else ""
            # How you add a model depends on who serves it. A commercial model is not pulled — it
            # needs an API key for its vendor. Telling a user to `ollama pull gpt-6.1-sol` would send
            # them after something that does not exist.
            provider = str((pool.meta_by_mid.get(g.mid) or {}).get("provider") or "ollama")
            how = (f"ollama pull {g.alias}" if provider == "ollama"
                   else f"{PACKAGE_NAME} providers set {provider}  ({g.alias})")
            lines.append(f"  {how:40s} +{g.best_gain_pt:.1f} pt at {g.where}{vs}")
    if status.unmeasured_aliases:
        lines.append("Installed but not measured (pass-through only): "
                     + ", ".join(status.unmeasured_aliases))
    eff = num_ctx or OLLAMA_DEFAULT_NUM_CTX
    maxes = [c for c in status.context.values() if c]
    if maxes:
        note = ("(Ollama's default; inputs longer than this are cut — set num_ctx higher if you need it)"
                if eff == OLLAMA_DEFAULT_NUM_CTX else "(num_ctx setting)")
        lines.append(f"Context window in use: {eff} tokens {note}; installed models support up to "
                     f"{min(maxes)}–{max(maxes)}")
        below = sorted(a for a, c in status.context.items() if c and c < eff)
        if below:
            lines.append(f"  smaller than num_ctx (guard uses the model's own limit): {', '.join(below)}")
    if artifacts is not None:
        missing_files = [k for k, ok in artifacts.items() if not ok]
        lines.append("Local files: "
                     + ("all present" if not missing_files else "MISSING " + ", ".join(missing_files)))
    if brain_available is not None:
        if brain_available:
            lines.append(f"Classifier: ready ({classifier_note or 'installed'}; the embedding model is "
                         "fetched on first start and cached)")
        else:
            lines.append(f"Classifier: not available ({classifier_note or 'unknown'}) — requests are routed "
                         "without a category (as GENERAL) by your rules and the cloud")
    return "\n".join(lines)
