"""`rules check`: what is wrong with routing_rules.yaml, found by reading the file rather than by a
request going astray.

`rules` says what the file means; this says what will not work the way it reads. The mistakes it
looks for are the ones that are silent at run time — the daemon does not raise for any of them:

  - a rule that never runs: its model is not installed, its vendor has no key, the constraints deny
    it, or an earlier rule already matches everything it matches (shadowed);
  - a regex that also matches the text a tool adds to every request (Aider's instructions contain
    `code`, `file`, `content` and `format`, so with such a regex every Aider request takes the
    coder rule), or that matches everything;
  - `dynamic` without a cloud API key (falls to the cheapest installed model);
  - `models` entries that cannot be used (not installed, a measured model, a commercial vendor
    without a key or without a request shape);
  - constraints that leave no installed model;
  - a preset section whose markers do not close (`rules update` cannot find it).

A file that does not parse is one finding with the parser's message. Nothing here calls a model or
the cloud; the check is on the file and this machine's state (installed models, keys).
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable
from dataclasses import dataclass

import yaml

from orchelio.branding import PACKAGE_NAME, PRODUCT_NAME
from orchelio.schemas.rules import RouteCondition, Rules

from . import rules_wizard as rw
from .glyphs import BAD, OK, WARN

ERROR, WARNING, NOTE = "error", "warn", "note"


@dataclass
class Finding:
    level: str      # error | warn | note
    where: str      # "rule 3", "fallback", "models", "constraints", "file"
    message: str
    # the command that fixes it, printed on its own line so the next step is unmistakable
    # ("no API key" alone says neither which key, nor what to do about it)
    action: str | None = None
    action_note: str | None = None

    def line(self) -> str:
        glyph = {ERROR: BAD, WARNING: WARN, NOTE: "   note:"}[self.level]
        head = f"{glyph} {self.where}: {self.message}"
        if self.action is None:
            return head
        tail = f"\n   → run this in a terminal:  {self.action}"
        return head + tail + (f"\n     {self.action_note}" if self.action_note else "")


@dataclass
class Machine:
    """What the check needs to know about this machine."""
    installed: set[str]                       # local aliases installed in Ollama
    providers_with_key: set[str]              # commercial vendors that have a key here
    measured: set[str]                        # aliases the tables know (local and commercial)
    providers_in_table: set[str] = None       # vendors the measured table knows (request shape reusable)
    tools_seen: set[str] = None               # preset names seen in the last 7 days
    has_cloud: bool = True
    provider_of: Callable[[str], str | None] | None = None   # alias → provider for pool models

    def __post_init__(self) -> None:
        if self.tools_seen is None:
            self.tools_seen = set()
        if self.providers_in_table is None:
            self.providers_in_table = set(self.providers_with_key)


def _ref_key(use) -> str:
    return f"{use.provider}/{use.model}"


def _runs(use, m: Machine, rules: Rules) -> tuple[bool, str | None]:
    """Whether a fixed `use` can run here, and why not."""
    if use == rw.DYNAMIC:
        return True, None
    provider = str(use.provider)
    if provider == "ollama":
        declared = {x.ref.model for x in rules.models if str(x.ref.provider) == "ollama"}
        if use.model not in m.installed and use.model not in declared:
            return False, f"{use.model} is not installed (ollama pull {use.model})"
    elif provider not in m.providers_with_key:
        return False, f"this machine has no Provider API Key for {provider}"
    cons = rules.constraints
    if cons is not None and not cons.permits(use):
        return False, f"{_ref_key(use)} is denied by `constraints`"
    return True, None


def _key_action(why: str, use) -> str | None:
    """`providers set <vendor>` when the reason was a missing Provider API Key."""
    if "Provider API Key" not in why or use == rw.DYNAMIC:
        return None
    return f"{PACKAGE_NAME} providers set {use.provider}"


def _range_covers(a, b) -> bool:
    """Range `a` contains range `b` (either may be None = unbounded)."""
    if a is None:
        return True
    if b is None:
        return False
    lo_ok = a.min is None or (b.min is not None and a.min <= b.min)
    hi_ok = a.max is None or (b.max is not None and a.max >= b.max)
    return lo_ok and hi_ok


def covers(a: RouteCondition, b: RouteCondition) -> bool:
    """True when `a` matches every request `b` matches, so a rule with `a` placed earlier makes the
    rule with `b` unreachable. Conservative: a regex is only "covered" by the identical regex."""
    if a.category is not None and a.category != b.category:
        return False
    if a.format is not None and a.format != b.format:
        return False
    if a.regex is not None and a.regex != b.regex:
        return False
    if a.min_input_tokens is not None and (b.min_input_tokens is None
                                           or a.min_input_tokens > b.min_input_tokens):
        return False
    if a.max_input_tokens is not None and (b.max_input_tokens is None
                                           or a.max_input_tokens < b.max_input_tokens):
        return False
    if a.priority is not None:
        if b.priority is None:
            return False
        for axis in ("quality", "cost", "speed"):
            if not _range_covers(getattr(a.priority, axis), getattr(b.priority, axis)):
                return False
    return True


def _describe(when: RouteCondition) -> str:
    parts = []
    if when.category is not None:
        parts.append(f"category={when.category}")
    if when.format is not None:
        parts.append(f"format={when.format}")
    if when.regex is not None:
        parts.append(f'regex="{when.regex}"')
    if when.min_input_tokens is not None:
        parts.append(f"min_input_tokens={when.min_input_tokens}")
    if when.max_input_tokens is not None:
        parts.append(f"max_input_tokens={when.max_input_tokens}")
    if when.priority is not None:
        parts.append("priority=…")
    return " and ".join(parts)


# every key the file can contain, for "did you mean" on an unknown one
_KNOWN_KEYS = ("models", "routes", "fallback", "constraints", "default_priority", "when", "use", "category",
               "format", "regex", "min_input_tokens", "max_input_tokens", "priority", "provider", "model",
               "ref", "quality", "context_window", "allow", "deny", "cost", "speed", "min", "max")
_UNION_TAILS = {"ModelRef", "literal['dynamic']", "Dynamic", "function-after[_non_empty_and_ordered(), "
                "RouteCondition]"}


@dataclass
class Mistake:
    line: int | None      # 1-based line in the file, when it could be located
    path: str             # "routes[0].use", "fallback", ""
    message: str
    source: str = ""      # the offending line, stripped


def _line_of(text: str, loc: tuple) -> int | None:
    """The file line of a pydantic location (`('routes', 0, 'use')`), by walking the YAML node tree;
    a union-member tail (`'ModelRef'`) stops the walk at the key before it."""
    try:
        node = yaml.compose(text)
    except yaml.YAMLError:
        return None
    if node is None:
        return None
    line = node.start_mark.line
    for part in loc:
        if isinstance(node, yaml.MappingNode) and isinstance(part, str):
            for k, v in node.value:
                if getattr(k, "value", None) == part:
                    line, node = k.start_mark.line, v
                    break
            else:
                break
        elif isinstance(node, yaml.SequenceNode) and isinstance(part, int) and part < len(node.value):
            node = node.value[part]
            line = node.start_mark.line
        else:
            break
    return line + 1


def _path(loc: tuple) -> str:
    out = ""
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        elif part in _UNION_TAILS or part.startswith("function-after") or part.startswith("literal["):
            continue
        else:
            out += ("." if out else "") + part
    return out


def mistakes(text: str, exc: Exception) -> list[Mistake]:
    """What is wrong, where. YAML syntax errors carry their own line; pydantic errors are mapped to
    the line of the key they are about, duplicates from union members collapsed to one."""
    src = text.split("\n")

    def at(line: int | None) -> str:
        return src[line - 1].strip() if line and 0 < line <= len(src) else ""

    if isinstance(exc, yaml.YAMLError):
        mark = getattr(exc, "problem_mark", None)
        line = mark.line + 1 if mark else None
        what = getattr(exc, "problem", None) or str(exc).split("\n")[0]
        ctx = getattr(exc, "context", None)
        cmark = getattr(exc, "context_mark", None)
        where = f" ({ctx}" + (f" started on line {cmark.line + 1}" if cmark else "") + ")" if ctx else ""
        return [Mistake(line, "", f"YAML syntax: {what}{where}", at(line))]
    errors = getattr(exc, "errors", None)
    if not callable(errors):
        return [Mistake(None, "", str(exc).split("\n")[0])]
    seen: dict[tuple, Mistake] = {}
    for err in errors():
        loc = tuple(err.get("loc") or ())
        path = _path(loc)
        line = _line_of(text, loc)
        key = (line, path)
        kind = err.get("type", "")
        got = err.get("input")
        last = str(loc[-1]) if loc else ""
        if kind == "extra_forbidden":
            close = difflib.get_close_matches(last, _KNOWN_KEYS, n=1, cutoff=0.6)
            hint = f" (did you mean `{close[0]}`?)" if close else ""
            msg = f"unknown key `{last}`{hint}"
            path = _path(loc[:-1])
            key = (line, path, "extra")
        elif kind == "missing":
            msg = f"`{last}` is missing"
            path = _path(loc[:-1])
            key = (line, path, "missing")
        elif kind in ("model_type", "literal_error", "dict_type", "model_attributes_type") and \
                (path.endswith("use") or path == "fallback"):
            msg = f"must be `dynamic` or {{provider: ..., model: ...}}, got {got!r}"
        elif kind == "enum":
            msg = err.get("msg", "")
        elif kind == "value_error":
            msg = str(err.get("msg", "")).removeprefix("Value error, ")
        else:
            msg = err.get("msg", "")
        if key in seen:
            continue
        seen[key] = Mistake(line, path, msg, at(line))
    return sorted(seen.values(), key=lambda m: (m.line or 0, m.path))


def explain_error(text: str, exc: Exception) -> list[str]:
    """Lines for the terminal: `line 15  use: dynamic1` then `↳ must be ...`."""
    out: list[str] = []
    for m in mistakes(text, exc):
        where = f"line {m.line}" if m.line else "somewhere"
        out.append(f"   {where:<8}  {m.source}".rstrip())
        out.append(f"             ↳ {m.path + ': ' if m.path else ''}{m.message}")
    return out


def summary_error(text: str, exc: Exception) -> str:
    """One line for `serve` / `status`: the first mistake and how many more."""
    ms = mistakes(text, exc)
    if not ms:
        return str(exc).split("\n")[0][:200]
    m = ms[0]
    where = f"line {m.line}: " if m.line else ""
    more = f" (+{len(ms) - 1} more)" if len(ms) > 1 else ""
    return f"{where}{m.path + ': ' if m.path else ''}{m.message}{more}"


def check(text: str, m: Machine) -> list[Finding]:
    out: list[Finding] = []
    try:
        rules = rw.validate(text)
    except Exception as e:
        ms = mistakes(text, e)
        out.append(Finding(ERROR, "file", f"cannot be read — {len(ms)} mistake(s)"))
        for ln in explain_error(text, e):
            out.append(Finding(NOTE, "", ln))
        return out

    # section markers that do not close: `rules update` would not find the section
    opened = [ln for ln in text.split("\n") if ln.startswith("# >>> ")]
    closed = {s.name for s in rw.sections(text)}
    for ln in opened:
        mm = rw._MARK.match(ln)
        name = (mm.group("name") or (mm.group("what"))) if mm else ln
        if mm and name not in closed:
            out.append(Finding(WARNING, "file", f"section `{name}` is opened with `# >>>` but never "
                                                f"closed with `# <<<`, so `{PACKAGE_NAME} rules update` "
                                                "cannot find it"))

    routes = list(rules.routes)
    live: list[bool] = []
    for i, r in enumerate(routes, 1):
        where = f"rule {i} ({_describe(r.when)})"
        ok, why = _runs(r.use, m, rules)
        live.append(ok)
        if not ok:
            out.append(Finding(WARNING, where, f"never runs — {why}; the next rule is tried instead",
                               action=_key_action(why, r.use)))
        if r.use == rw.DYNAMIC and not m.has_cloud:
            out.append(Finding(WARNING, where, "`dynamic` needs a cloud API key; without one this falls to "
                                               "the cheapest installed model"))
        if r.when.regex is not None:
            earlier = {routes[j].when.regex for j in range(i - 1) if live[j]}
            taken = {t for t in rw.PRESET_ORDER
                     if rw.PRESETS[t].fingerprint and rw.PRESETS[t].fingerprint in earlier}
            _check_regex(out, where, r.when.regex, m, taken_by_earlier=taken)
        for j in range(i - 1):
            if live[j] and covers(routes[j].when, r.when):
                out.append(Finding(WARNING, where, f"never reached — rule {j + 1} "
                                                   f"({_describe(routes[j].when)}) already matches "
                                                   "everything this rule matches"))
                break

    fb = rules.fallback
    if fb != rw.DYNAMIC:
        ok, why = _runs(fb, m, rules)
        if not ok:
            out.append(Finding(ERROR, "fallback", f"{why} — a request that reaches the fallback gets "
                                                  "`no_candidates`"))
    elif not m.has_cloud:
        out.append(Finding(WARNING, "fallback", "`dynamic` needs a cloud API key; without one every "
                                                "unmatched request goes to the cheapest installed model"))

    for d in rules.models:
        where = f"models ({_ref_key(d.ref)})"
        provider = str(d.ref.provider)
        if d.ref.model in m.measured:
            out.append(Finding(ERROR, where, "this model is in the measured tables; remove it from `models` "
                                             "(the daemon refuses the file at request time otherwise)"))
        elif provider == "ollama":
            if d.ref.model not in m.installed:
                out.append(Finding(WARNING, where, f"not installed (ollama pull {d.ref.model}), so it is "
                                                   "never a candidate"))
        else:
            # a declared commercial model needs a key for its vendor, and a request shape the daemon
            # knows — inherited from the table when the vendor is in it, declared otherwise (§7)
            if provider not in m.providers_with_key:
                out.append(Finding(WARNING, where,
                                   f"this machine has no Provider API Key for {provider}, so this model "
                                   "is never a candidate",
                                   action=f"{PACKAGE_NAME} providers set {provider}",
                                   action_note=f"(it asks for the key from {provider}'s own console "
                                               "and keeps it on this machine; it never reaches the "
                                               f"{PRODUCT_NAME} cloud)"))
            if not d.backend and provider not in m.providers_in_table:
                out.append(Finding(ERROR, where, f"{provider} is not in the measured table, so this entry "
                                                 "must say `backend` (responses / openai_compat / "
                                                 "messages; openai_compat also needs `base_url`) — "
                                                 "otherwise the daemon cannot call it"))
            if d.price and d.price.input == 0 and d.price.output == 0:
                out.append(Finding(NOTE, where, "`price` is 0, so the cost axis of User Priority treats "
                                                "this model as free — check the vendor's price page"))

    cons = rules.constraints
    if cons is not None and (cons.allow is not None or cons.deny):
        declared = {x.ref.model for x in rules.models if str(x.ref.provider) == "ollama"}
        candidates = []
        for alias in sorted(m.installed | declared):
            ref = type("Ref", (), {"provider": "ollama", "model": alias, "key": f"ollama/{alias}"})()
            if cons.permits(ref):
                candidates.append(alias)
        for p in m.providers_with_key:
            for alias in m.measured:
                prov = m.provider_of(alias) if m.provider_of else None
                if prov == p:
                    ref = type("Ref", (), {"provider": p, "model": alias, "key": f"{p}/{alias}"})()
                    if cons.permits(ref):
                        candidates.append(alias)
        if not candidates:
            out.append(Finding(ERROR, "constraints", "allow / deny leave no usable model on this machine — "
                                                     "every routed request would get `no_candidates`"))
    return out


def _check_regex(out: list[Finding], where: str, pattern: str, m: Machine,
                 taken_by_earlier: set[str] | None = None) -> None:
    """`taken_by_earlier`: tools whose fingerprint rule sits above this one, so their requests never
    reach it — the collision is then a note, not a warning."""
    try:
        rx = re.compile(pattern)
    except re.error as e:          # the schema already refuses these; kept for a hand-built Rules
        out.append(Finding(ERROR, where, f"invalid regex: {e}"))
        return
    if rx.search("") is not None:
        out.append(Finding(WARNING, where, "this regex matches the empty string, so it matches every "
                                           "request"))
        return
    for name in rw.PRESET_ORDER:
        p = rw.PRESETS[name]
        sample = rw.TOOL_TEXT_SAMPLES.get(name)
        if not sample or (p.fingerprint and pattern == p.fingerprint):
            continue
        hit = rx.search(sample)
        if hit is None:
            continue
        if taken_by_earlier and name in taken_by_earlier:
            out.append(Finding(NOTE, where, f"also matches the text {p.tool} adds to its requests "
                                            f"(\"{hit.group(0)[:30]}\"), but an earlier rule with {p.tool}'s "
                                            "fingerprint takes those requests first, so this is harmless "
                                            "as long as that order stays"))
            continue
        seen = name in m.tools_seen
        level = WARNING if seen else NOTE
        tail = " — seen here in the last 7 days" if seen else ""
        out.append(Finding(level, where, f"also matches the text {p.tool} adds to its requests "
                                         f"(\"{hit.group(0)[:30]}\"), so every {p.tool} request would take "
                                         f"this rule{tail}"))


def report(path, text: str, m: Machine) -> tuple[list[str], int]:
    """Lines for the terminal and the exit code: 0 clean, 1 warnings, 2 errors / unreadable."""
    findings = check(text, m)
    lines: list[str] = []
    errors = [f for f in findings if f.level == ERROR]
    warns = [f for f in findings if f.level == WARNING]
    notes = [f for f in findings if f.level == NOTE]
    if errors and errors[0].where == "file":
        lines.append(f"{BAD} {path} cannot be read — {errors[0].message[len('cannot be read — '):]}; "
                     "a running daemon keeps the last version it could read")
        lines += [n.message for n in notes]
        return lines, 2
    try:
        n = len(rw.validate(text).routes)
    except Exception:
        n = 0
    lines.append(f"{OK} {path} reads as {n} route(s)")
    for f in errors + warns + notes:
        lines.append(f.line())
    if not findings:
        lines.append(f"{OK} nothing found that would not work the way it reads")
    return lines, (2 if errors else 1 if warns else 0)


__all__ = ["ERROR", "Finding", "Machine", "Mistake", "NOTE", "WARNING", "check", "covers", "explain_error",
           "mistakes", "report", "summary_error"]
