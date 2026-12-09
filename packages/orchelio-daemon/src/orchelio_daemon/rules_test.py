"""`rules test "<text>"`: which rule a request would take, and why the others would not.

`rules check` finds what is wrong in the file; this answers the other question a rule author has:
"does *this* request go where I meant?". Why it is needed: a summarisation request written to hit
`category: NLP` can be classified SCIENCE, which no reading of the file reveals. The text goes
through the daemon's own steps (classifier, format inference, token estimate, the rules top-down
with the same `matches`), and nothing is executed: no model is called and the cloud is not asked.
When no rule decides, the answer says so ("AI Routing would choose") instead of guessing.

`--tool aider` reproduces what was measured with Aider rather than guessing: the fingerprint
(`*file listing*`) is attached so the Aider rules can match, the category is set to GENERAL (Aider's
instructions swamp the classifier on every request) and ~780 tokens are added (their size). Aider's
prompt itself is not shipped; a lookalike text classified differently (SCIENCE) when tried.
"""

from __future__ import annotations

from orchelio.schemas import PRESETS, Priority
from orchelio_core import route as core_route
from orchelio_core import utility
from orchelio_core.format import infer_format
from orchelio_core.prompts import classification_text, last_user_text, messages_to_prompt

from . import rules_wizard as rw
from .glyphs import OK, WARN

PRIORITY_WORDS = {"cost": "frugal", "speed": "fast", "quality": "quality", "balanced": "balanced"}
# Measured with Aider 0.86.2 (whole format): its instructions add ~780 tokens to the user
# turn and the classifier then answers GENERAL for every request. The instructions themselves are not
# shipped, so --tool aider applies the measured effect instead of a lookalike text.
AIDER_INSTRUCTION_TOKENS = 780
AIDER_CATEGORY = "GENERAL"


def parse_priority(spec: str | None, default: dict) -> tuple[dict, str]:
    """'quality' / 'cost' / 'frugal' / '8,2,0' → {quality, cost, speed}, and where it came from."""
    if not spec:
        return dict(default), "default_priority"
    name = PRIORITY_WORDS.get(spec.lower(), spec.lower())
    if name in PRESETS:
        p = PRESETS[name]
        return {"quality": p.quality, "cost": p.cost, "speed": p.speed}, f"--priority {spec}"
    parts = [x.strip() for x in spec.replace("/", ",").split(",")]
    if len(parts) == 3 and all(x.isdigit() for x in parts):
        p = Priority(quality=int(parts[0]), cost=int(parts[1]), speed=int(parts[2]))
        return {"quality": p.quality, "cost": p.cost, "speed": p.speed}, f"--priority {spec}"
    raise ValueError("--priority takes quality / cost / speed / balanced (or frugal / fast), or three "
                     "integers summing to 10 such as 8,2,0")


def _why_not(when, *, category, fmt, in_tok: int, user_text: str, pri: Priority) -> str:
    """The first condition of `when` that this request fails, in the words the file uses."""
    if when.category is not None and when.category != category:
        return f"category is {category or 'unknown'}, the rule wants {when.category}"
    if when.format is not None and when.format != fmt:
        return f"format is {fmt}, the rule wants {when.format}"
    if when.regex is not None:
        import re
        if re.search(when.regex, user_text) is None:
            return "the regex is not found in the last user message"
    if when.min_input_tokens is not None and in_tok < when.min_input_tokens:
        return f"{in_tok} tokens is under min_input_tokens {when.min_input_tokens}"
    if when.max_input_tokens is not None and in_tok > when.max_input_tokens:
        return f"{in_tok} tokens is over max_input_tokens {when.max_input_tokens}"
    if when.priority is not None and not when.priority.matches(pri):
        return f"priority q={pri.quality} c={pri.cost} s={pri.speed} is outside the rule's range"
    return "no condition failed"


def explain(svc, text: str, *, priority: str | None, tool: str | None) -> tuple[list[str], int]:
    """Lines for the terminal and the exit code (0; 2 when the rules file cannot be read)."""
    svc.refresh_rules()
    lines: list[str] = []
    if svc.rules_error:
        lines.append(f"{WARN} {svc.rules_error} — testing against the rules in force (the last readable "
                     "version)")
    rules = svc.rules
    path = svc.settings.rules_path
    if rules is None:
        lines.append(f"{WARN} no rules file at {path}: every request is AI Routing (nothing to test)")
        return lines, 0

    content = text
    attached = ""
    if tool == "aider":
        attached = rw.TOOL_TEXT_SAMPLES["aider"]      # carries the `*file listing*` fingerprint
        content = f"{text}\n\n{attached}"
    messages = [{"role": "user", "content": content}]
    prompt = messages_to_prompt(messages)
    in_tok = int(len(prompt) / utility.CHARS_PER_TOKEN)
    fmt = infer_format(prompt, code_text=last_user_text(messages))
    category: str | None = None
    disp = svc.dispatcher
    if disp is not None:
        category = disp.predict([classification_text(messages)])[0]
    if tool == "aider":
        # the measured effect, not what the lookalike text happens to classify as
        in_tok = int(len(text) / utility.CHARS_PER_TOKEN) + AIDER_INSTRUCTION_TOKENS
        category = AIDER_CATEGORY if disp is not None else None
    default = svc.resolve_priority(None, None)
    try:
        pri_d, pri_from = parse_priority(priority, default)
    except ValueError as e:
        return [f"❌ {e}"], 2
    pri = Priority(**pri_d)

    head = text if len(text) <= 60 else text[:57] + "…"
    lines.append(f"Rules file: {path} ({len(rules.routes)} route(s))")
    lines.append(f"Text: \"{head}\""
                 + ("  [as Aider sends it: its instructions attached]" if attached else ""))
    cat_s = category or "unknown (no classifier)"
    if tool == "aider" and category is not None:
        cat_s = f"{AIDER_CATEGORY} (Aider's instructions swamp the classifier — measured)"
    tok_s = (f"{in_tok} tokens (+{AIDER_INSTRUCTION_TOKENS} from Aider's instructions, measured)"
             if tool == "aider" else f"{in_tok} tokens")
    lines.append(f"category {cat_s}, format {fmt}, {tok_s}, priority q={pri.quality} c={pri.cost} "
                 f"s={pri.speed} ({pri_from})")
    if category is None:
        lines.append(f"   {WARN} the classifier is not available here, so `category` conditions cannot match")

    try:
        installed = set(svc.installed_mids())
    except Exception:
        installed = set()
    pool = svc.pool
    mids = core_route.eligible_mids(pool, rules, sorted(installed) if installed else None, None)
    decided: str | None = None
    decided_by: int | None = None
    user_text = last_user_text(messages)
    for i, r in enumerate(rules.routes, 1):
        cond = core_route.describe_when(r.when)
        if len(cond) > 44:                       # keep the verdict column aligned for long regexes
            cond = cond[:43] + "…"
        if decided is not None:
            lines.append(f"  {i}. {cond:<44} (not reached)")
            continue
        hit = r.when.matches(priority=pri, input_tokens=in_tok, last_user_text=user_text, format=fmt,
                             category=category)
        if not hit:
            why = _why_not(r.when, category=category, fmt=fmt, in_tok=in_tok, user_text=user_text, pri=pri)
            lines.append(f"  {i}. {cond:<44} no — {why}")
            continue
        if r.use == rw.DYNAMIC:
            lines.append(f"  {i}. {cond:<44} {OK} matched → AI Routing (use: dynamic)")
            decided, decided_by = rw.DYNAMIC, i
            continue
        mid = core_route._resolve_mid(pool, r.use)
        if mid is None or mid not in mids:
            lines.append(f"  {i}. {cond:<44} matched, but {r.use.key} cannot run here (not installed or "
                         "not permitted) → skipped, the next rule is tried")
            continue
        lines.append(f"  {i}. {cond:<44} {OK} matched → {r.use.key}")
        decided, decided_by = r.use.key, i

    fb = rules.fallback
    if decided is None:
        if fb == rw.DYNAMIC:
            n = len(mids)
            lines.append(f"→ AI Routing (no rule matched; fallback: dynamic): the cloud would choose among "
                         f"{n} candidate(s) at this priority — not simulated here")
        else:
            mid = core_route._resolve_mid(pool, fb)
            if mid is None or mid not in mids:
                lines.append(f"→ ❌ no rule matched and the fallback {fb.key} cannot run here: the request "
                             "would get `no_candidates`")
            else:
                lines.append(f"→ {fb.key}  (no rule matched; fallback) — decided on this machine, the cloud "
                             "is not asked")
    elif decided == rw.DYNAMIC:
        lines.append(f"→ AI Routing by rule {decided_by}: the cloud would choose among {len(mids)} "
                     "candidate(s) at this priority — not simulated here")
    else:
        lines.append(f"→ {decided}  decided by rule {decided_by} on this machine; the cloud is not asked, "
                     "and the priority does not apply")
    return lines, 0


__all__ = ["PRIORITY_WORDS", "explain", "parse_priority"]
