"""The one entry point of routing: request → internal Plan.

    route(messages, priority, pool, dispatcher, rules=None, installed=None, target=None,
          tests=None, conf_scores=None, max_alternatives=3, selector=None)  → Plan

Order of evaluation (contract §7):
  1. text view of the request (prompts.messages_to_prompt) → input tokens, inferred format
  2. category from the dispatcher (only if a rule or dynamic fallback needs it)
  3. static rules top-down; first match wins (`use` = model → done, `use` = "dynamic" → step 4)
  4. dynamic: candidates from the pool (restricted to installed ∩ target ∩ allow − deny; code cascades
     only when `tests` were given), the best one for the priority, runners-up as alternatives
  5. nothing left → NoCandidates

Two halves. Steps 1–3 need the text and run where the text is (the daemon). Step 4 needs only
`Features` (category, format, length, priority, candidates — never the text) and the tables (`Pool`);
it runs on the cloud (contract §11) and is not in this package: `route()` hands the Features to the
`selector` it is given (the daemon's cloud client) and raises NoCandidates when there is none, so a
daemon without a cloud falls back the way §11.6 says.

The Plan carries what the executor needs (kind / steps / escalation / stop rule / theta) and what the
contract exposes (`single`, `alternatives`); the daemon decides which parts to show.
`Rules` is duck-typed: any object with `.routes`, `.fallback`, `.constraints.permits(ref)`, `.models`
(the SDK's contract `Rules` type satisfies it) or None.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from . import utility
from .format import infer_format
from .pool import Pool, routable_mids
from .prompts import classification_text, last_user_text, messages_to_prompt

DYNAMIC = "dynamic"


class NoCandidates(Exception):
    """Constraints / installation left nothing to route to (contract: 422 no_candidates)."""


@dataclass
class Plan:
    # single | cascade_parallel | cascade_sequential | agreement_gate | confidence_gate | vote
    kind: str
    # model ids (mids) to run: in order (sequential) or together (parallel / gate)
    steps: list[str]
    escalation: str | None = None   # gate fallback model
    stop_rule: str | None = None
    theta: float | None = None
    single: str | None = None       # the one model to call if calling only one (contract §5 `model`)
    alternatives: list[str] = field(default_factory=list)   # runners-up among single models
    category: str | None = None
    format: str | None = None
    input_tokens: int = 0
    utility: float | None = None
    matched_rule: int | None = None  # index into rules.routes when a static rule decided
    rationale: str = ""
    candidate: dict | None = None   # the chosen candidate row (debug; not part of the contract)
    classify_ms: float = 0.0        # time spent in the dispatcher (set by the caller that timed it)
    # contract §11.6: where the plan came from — local | cloud | cache | static | default —
    # and, for the fallbacks, why the cloud did not answer. `estimates` is the cloud's
    # {chosen, baseline} cost / time / accuracy (§11.3), kept for the daemon's stats.
    plan_source: str = "local"
    fallback_reason: str | None = None
    estimates: dict | None = None
    ttl_s: float = 0.0              # how long the daemon may reuse this plan for the same request shape
    gate: dict | None = None        # confidence-gate spec for `confidence_gate` plans (cloud → daemon, §11.3)
    # contract §11.3: the cloud signs each decision and names the table version
    # and the monitor number it was made under; the daemon reuses the plan while those still hold
    plan_token: str | None = None
    pool_version: str | None = None
    monitor_update_no: int | None = None

    @property
    def models(self) -> list[str]:
        return list(dict.fromkeys(self.steps + ([self.escalation] if self.escalation else [])))


@dataclass
class Features:
    """Everything the dynamic selection needs — and nothing that identifies the text (contract §11.2).
    Built by `route()` after the text-side steps; the selector turns it into a Plan with the tables."""

    category: str | None            # dispatcher output (None → select raises NoCandidates)
    format: str | None              # inferred output format: mc | cls | gen | code
    input_tokens: float             # estimated input length (chars / CHARS_PER_TOKEN, may be fractional)
    priority: dict                  # {"quality", "cost", "speed"} as given (0–10, sum 10)
    candidates: list[str]           # eligible mids: installed ∩ target ∩ allow − deny (pool order)
    tests_available: bool = False   # visible tests present → code cascades may be candidates
    conf_scores: dict | None = None # confidence-gate scores when the caller has them
    category_assumed: bool = False  # no classifier: `category` is the configured default
    matched_rule: int | None = None # a `use: dynamic` rule sent us here (explain: "rule #i → dynamic")
    streaming: bool = False         # the caller streams to a reader → the speed axis is what the reader
                                    # feels (first visible character), not completion (felt_time_sec)


def _ref_key(pool: Pool, mid: str, provider: str) -> Any:
    """A minimal object with `.key` for Constraints.permits (avoids importing the SDK's ModelRef)."""
    alias = pool.alias_of(mid)
    return type("Ref", (), {"provider": provider, "model": alias, "key": f"{provider}/{alias}"})()


def _resolve_mid(pool: Pool, ref: Any) -> str | None:
    """SDK ModelRef / dict / str → pool mid (by alias, then by mid)."""
    if ref is None:
        return None
    name = getattr(ref, "model", None) or (ref.get("model") if isinstance(ref, dict) else str(ref))
    return pool.mid_of_alias(name) or (name if name in pool.meta_by_mid else None)


def eligible_mids(pool: Pool, rules: Any, installed: list[str] | None, target: list[str] | None,
                  provider: str = "ollama") -> list[str]:
    """installed ∩ target ∩ allow − deny, as mids (pool order preserved)."""
    mids = pool.model_ids if installed is None else [m for m in pool.model_ids if m in set(installed)]
    if target:
        wanted = set()
        for t in target:
            mid = pool.mid_of_alias(t) or (t if t in pool.meta_by_mid else None)
            if mid:
                wanted.add(mid)
        mids = [m for m in mids if m in wanted]
    constraints = getattr(rules, "constraints", None)
    if constraints is not None:
        mids = [m for m in mids if constraints.permits(_ref_key(pool, m, provider))]
    return mids


def describe_when(when: Any) -> str:
    """Human-readable form of a rule condition for explain: "format=code", "category=MATH",
    "input_tokens>=300", "priority.speed>=5", "regex=…". Works with the SDK's RouteCondition (pydantic)
    and with any object exposing the same attribute names."""
    parts: list[str] = []
    get = (lambda k: getattr(when, k, None)) if not isinstance(when, dict) else when.get
    for key in ("category", "format", "regex"):
        v = get(key)
        if v is not None:
            parts.append(f"{key}={v}")
    lo, hi = get("min_input_tokens"), get("max_input_tokens")
    if lo is not None:
        parts.append(f"input_tokens>={lo}")
    if hi is not None:
        parts.append(f"input_tokens<={hi}")
    pri = get("priority")
    if pri is not None:
        for axis in ("quality", "cost", "speed"):
            rng = getattr(pri, axis, None) if not isinstance(pri, dict) else pri.get(axis)
            if rng is None:
                continue
            mn = getattr(rng, "min", None) if not isinstance(rng, dict) else rng.get("min")
            mx = getattr(rng, "max", None) if not isinstance(rng, dict) else rng.get("max")
            if mn is not None:
                parts.append(f"priority.{axis}>={mn}")
            if mx is not None:
                parts.append(f"priority.{axis}<={mx}")
    return ", ".join(parts) if parts else "no conditions"


def _needs_category(rules: Any) -> bool:
    """The dispatcher is needed when anything can lead to dynamic routing (fallback or a `use: dynamic`
    rule) or a rule conditions on the category. Otherwise the rules run without the brain (contract §7)."""
    if rules is None:
        return True
    if getattr(rules, "fallback", DYNAMIC) == DYNAMIC:
        return True
    for r in getattr(rules, "routes", []):
        if getattr(r.when, "category", None) is not None or r.use == DYNAMIC:
            return True
    return False


def route(messages: list[dict], priority: dict, pool: Pool, dispatcher=None, *, rules: Any = None,
          installed: list[str] | None = None, target: list[str] | None = None,
          tests: list[str] | None = None, conf_scores: dict | None = None,
          max_alternatives: int = 3, provider: str = "ollama",
          category: str | None = None, fmt: str | None = None, in_tok: float | None = None,
          default_category: str | None = None, selector=None, streaming: bool = False) -> Plan:
    """See module docstring. `category` / `fmt` / `in_tok` may be passed precomputed (offline evaluation).
    `default_category` is used when no dispatcher is available (base install without the classifier):
    the plan is then chosen from that category's statistics and the rationale says so.
    `selector(features, pool, max_alternatives=...) -> Plan` performs the dynamic step (the daemon's cloud
    client); static rules never reach it, and without one a dynamic request raises NoCandidates.
    `streaming` says the caller streams the answer to a reader, which changes the speed axis to what the
    reader feels (utility.felt_time_sec). Static rules are unaffected: they name a model outright."""
    text = messages_to_prompt(messages)
    if in_tok is None:
        in_tok = len(text) / utility.CHARS_PER_TOKEN
    if fmt is None:
        # the code patterns see the latest user turn only: a tool's system prompt, and a code
        # block the model wrote earlier in the chat, must not decide this request's format
        fmt = infer_format(text, code_text=last_user_text(messages))
    mids = eligible_mids(pool, rules, installed, target, provider)

    # category (dispatcher) only when something needs it — on the user turns, not the system prompt
    assumed = False
    if category is None and _needs_category(rules):
        if dispatcher is not None:
            category = dispatcher.predict([classification_text(messages)])[0]
        elif default_category is not None:
            category, assumed = default_category, True

    # static rules
    routes = list(getattr(rules, "routes", []) or [])
    fallback = getattr(rules, "fallback", DYNAMIC)
    user_text = last_user_text(messages)
    from_pri = {"quality": priority.get("quality", 0), "cost": priority.get("cost", 0),
                "speed": priority.get("speed", 0)}
    decided: str | None = None
    matched: int | None = None
    for i, r in enumerate(routes):
        if not r.when.matches(priority=_PriorityView(from_pri), input_tokens=int(in_tok),
                              last_user_text=user_text, format=fmt, category=category):
            continue
        if r.use == DYNAMIC:
            matched = i
            break
        mid = _resolve_mid(pool, r.use)
        if mid is None or mid not in mids:
            continue  # rule points at a denied / absent model → skip to the next rule
        decided, matched = mid, i
        break
    if decided is None and matched is None and fallback != DYNAMIC:
        mid = _resolve_mid(pool, fallback)
        if mid is None or mid not in mids:
            raise NoCandidates("rules.fallback names a model that is not installed or not permitted")
        decided = mid
    if decided is not None:
        alias = pool.alias_of(decided)
        if matched is not None:
            why = f"static rule #{matched + 1} matched ({describe_when(routes[matched].when)}) → {alias}"
        elif routes:
            why = f"no static rule matched ({len(routes)} checked); rules.fallback → {alias}"
        else:
            why = f"rules.fallback → {alias}"
        # runners-up for the executor's failover, biggest first, as the daemon's own fallback plans
        # carry them. Without them one failure of the fixed model (a timeout, an empty request a tool
        # sends at start-up) would be returned as an error instead of the next model answering. Which
        # rule decided, and that a runner-up answered, stay in explain.
        runners = sorted((m for m in routable_mids(pool, mids) if m != decided),
                         key=lambda m: -float(pool.meta_by_mid[m].get("cost_output") or 0.0))
        return Plan(kind="single", steps=[decided], single=decided, category=category, format=fmt,
                    input_tokens=int(in_tok), matched_rule=matched, rationale=why,
                    alternatives=runners[:max_alternatives])

    # dynamic: hand the text-free features to the selector (the cloud). A model marked `routing: false`
    # is not among the candidates: a rule above may name it, nothing chooses it (pool.routable).
    features = Features(category=category, format=fmt, input_tokens=in_tok, priority=dict(from_pri),
                        candidates=routable_mids(pool, mids), tests_available=bool(tests),
                        conf_scores=conf_scores,
                        category_assumed=assumed, matched_rule=matched, streaming=streaming)
    if selector is None:
        raise NoCandidates("dynamic routing needs a selector (the cloud); none was given")
    return selector(features, pool, max_alternatives=max_alternatives)


class _PriorityView:
    """Minimal `.quality/.cost/.speed` object for RouteCondition.matches (no SDK import)."""

    def __init__(self, d: dict):
        self.quality, self.cost, self.speed = int(d["quality"]), int(d["cost"]), int(d["speed"])
