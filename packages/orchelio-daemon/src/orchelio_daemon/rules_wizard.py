"""`rules init` as a short dialogue, and the presets it writes.

Why presets. Rules that match on text collide with the text a tool adds to every request: Aider's
instructions contain `code`, `file`, `content` and `format`, so a rule on any of those words sends
every Aider request — "what is the deepest lake?" included — to the coder model. Nobody finds that
out without measuring, so the measured result ships as a preset
instead of as advice. A preset is a *section* of routing_rules.yaml that starts with the tool's
fingerprint (a string only that tool's requests contain), so several tools can share one file and
never see each other's rules.

Why a dialogue. Two questions (the tools in use, what matters more) and one choice per category
build the whole file; every question has a default, so Enter all the way through works. The
default for a category is what AI Routing would pick at the chosen priority (the selector's own
answer, not a second opinion), so a rule written here is "today's decision, fixed". Regular
expressions, length conditions, allow / deny lists are *not* asked for — the file keeps commented
examples instead — because a dialogue that composes regexes would help people write the broken
rule above. The dialogue ends by printing the one-line command that does the same, which is what
documentation, Docker and CI use (no terminal → no dialogue).

Sections are marked `# >>> preset: <name> <version> {params}` … `# <<< preset: <name>` so that
`rules` can label them and `rules update <name>` can replace one when a newer preset ships; the
params carry what the section was generated from and a hash of its body, so an edited section is
recognised and not silently overwritten.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from orchelio.branding import DOCS_URL, PACKAGE_NAME
from orchelio.schemas.chat import PRESETS as PRIORITY_PRESETS
from orchelio.schemas.rules import Rules
from orchelio_core.prompts import last_user_text

from .glyphs import OK, WARN

CATEGORIES = ("MATH", "CODE", "SCIENCE", "NLP", "GENERAL")
CATEGORY_HINT = {
    "MATH": "arithmetic, equations, word problems",
    "CODE": "write, fix or explain code",
    "SCIENCE": "physics, chemistry, biology, medicine",
    "NLP": "summarise, rewrite, classify, translate",
    "GENERAL": "everything else",
}
# the answer to "which matters more" → the named priority preset whose numbers go into default_priority
# (no new weights are invented here; contract §2 presets)
PRIORITY_ANSWERS = {"cost": "frugal", "quality": "quality", "speed": "fast", "balanced": "balanced"}
DYNAMIC = "dynamic"

# Measured roles inside the Aider preset (Aider 0.86.2, whole format):
# arithmetic answered correctly by qwen2-math:7b; a translation answered cleanly by gemma3:4b on the
# first turn only (it broke once the chat grew past ~850 tokens, so that rule is capped).
AIDER_ARITHMETIC_MODEL = "qwen2-math:7b"
AIDER_TRANSLATION_MODEL = "gemma3:4b"
AIDER_FIRST_TURN_TOKENS = 850
TRANSLATION_REGEX = "(?i)translate|翻訳"
# The two chores are scoped to Aider's requests with a lookahead on its fingerprint, so that a
# translation or a sum typed in another tool keeps following the rules by category (without the
# scope a translation from curl would take Aider's gemma3:4b rule instead of the NLP rule).
_AIDER_SCOPE = r"(?=.*\*file listing\*)"
AIDER_ARITHMETIC_REGEX = "(?s)" + _AIDER_SCOPE + "[0-9]+ *[-+×*/] *[0-9]+"
AIDER_TRANSLATION_REGEX = "(?is)" + _AIDER_SCOPE + "(?:translate|翻訳)"
# what each model did with Aider's file format when measured (shown next to the catch-all choices)
AIDER_MEASURED = {
    "gpt-6.1-sol": "kept the format and answered every request here",
    "qwen3:8b": "kept the format, but it got 4234+67878785 wrong and repeated itself on a general "
                "question until stopped",
    "qwen2.5-coder:3b": "could not keep the format (used its headings as filenames)",
    "qwen2-math:7b": "could not keep the format (copied the example out of Aider's instructions)",
    "gemma3:4b": "kept the format on the first turn only",
}


@dataclass(frozen=True)
class Preset:
    name: str               # the section name and the --preset value
    tool: str               # what the dialogue calls it
    version: str            # the tool version the section was measured with ("" = not tool-specific)
    fingerprint: str | None  # a regex only this tool's requests contain (detection, and the rules)
    summary: str            # one line for `rules presets`
    has_rules: bool         # False = a comment-only section (the category rules do the work)


PRESETS: dict[str, Preset] = {
    "plain": Preset("plain", "Your own code (SDK / curl / LangChain / LiteLLM)", "", None,
                    "no rules needed: the request arrives as you wrote it, so the category is read correctly",
                    False),
    "continue": Preset("continue", "Continue (VS Code / JetBrains)", "1.x",
                       r"reply with a title for the chat",
                       "its chat-title requests go to the smallest installed model; everything you type "
                       "follows your category rules (Continue keeps its instructions in the system message)",
                       True),
    "open-webui": Preset("open-webui", "Open WebUI", "0.6.x", r"### Task:",
                         "its background requests (chat titles, tags, follow-ups) go to the smallest "
                         "installed model; everything you type follows your category rules", True),
    "aider": Preset("aider", "Aider", "0.86.2", r"\*file listing\*",
                    "arithmetic and translation stay on this machine; everything else, code included, goes "
                    "to one model that can follow Aider's file format", True),
}
PRESET_ORDER = ("plain", "continue", "open-webui", "aider")
_FINGERPRINTS = {n: re.compile(p.fingerprint) for n, p in PRESETS.items() if p.fingerprint}

# What each tool adds to a request, condensed to the vocabulary measured in it, so that
# `rules check` can tell when a regex would also match a tool's own text. Not the tools' prompts.
TOOL_TEXT_SAMPLES = {
    "aider": ("Instructions from Aider: to suggest changes to a file, return the entire content of the "
              "updated file as a *file listing* in this format: the filename with its path on the first "
              "line, then the code in a fenced block; never skip or omit content."),
    "open-webui": ("### Task:\nGenerate a concise, 3-5 word title with an emoji summarizing the chat "
                   "history.\n### Guidelines:\n- The title should clearly represent the main theme.\n"
                   "### Output:\nJSON format: { \"title\": \"your concise title here\" }\n"
                   "### Chat History:\n<chat_history>USER: ...\nASSISTANT: ...</chat_history>\n"
                   "Generate 1-3 broad tags categorizing the main themes; suggest 3-5 relevant follow-up "
                   "questions."),
    "continue": ("Given the following chat, please reply with a title for the chat that is 3-4 words "
                 "in length, all words used should be directly related to the content of the chat."),
}


def detect_tool(messages: list[dict]) -> str | None:
    """The preset name of the tool that sent these messages, by its fingerprint in the last user
    turn (where Aider puts its instructions and Open WebUI its task header). None when unknown."""
    text = last_user_text(messages)
    for name, rx in _FINGERPRINTS.items():
        if rx.search(text):
            return name
    return None


# ── what the dialogue knows about this machine ──


@dataclass
class Candidate:
    alias: str
    provider: str                 # ollama | openai | anthropic | ...
    size: float                   # the compute proxy (cost_output): bigger = bigger model
    seconds: dict[str, float | None] = field(default_factory=dict)   # category → estimated wall time
    measured: bool | None = None  # True = speed measured on this machine; False = estimate; None = API

    @property
    def local(self) -> bool:
        return self.provider == "ollama"

    def time_note(self, category: str) -> str:
        s = self.seconds.get(category)
        if s is None:
            return "no speed estimate"
        secs = f"{s:.0f} s" if s >= 10 else f"{s:.1f} s"
        if self.measured is None:
            return f"{secs} per answer (our reference; commercial API)"
        if self.measured:
            return f"{secs} per answer (measured here)"
        return f"~{secs} per answer (estimated; this machine is still being measured)"


@dataclass
class Context:
    rules_path: Path
    candidates: list[Candidate]            # routable now: installed local models + vendors with a key
    unmeasured: list[str]                  # installed local models the tables do not know
    tools_seen: dict[str, float]           # preset name → last seen (epoch seconds)
    recommend: Callable[[str, dict], tuple[list[str], str]]   # (category, priority) → ranked aliases, why
    has_cloud: bool
    existing_text: str | None = None
    now: float = field(default_factory=time.time)
    backend_note: str | None = None        # e.g. "Ollama is not reachable" (the candidates are then empty)

    def candidate(self, alias: str) -> Candidate | None:
        return next((c for c in self.candidates if c.alias == alias), None)

    @property
    def local(self) -> list[Candidate]:
        return [c for c in self.candidates if c.local]

    @property
    def commercial(self) -> list[Candidate]:
        return [c for c in self.candidates if not c.local]

    def cheapest_local(self) -> Candidate | None:
        return min(self.local, key=lambda c: c.size) if self.local else None

    def biggest(self) -> Candidate | None:
        return max(self.candidates, key=lambda c: c.size) if self.candidates else None

    def seen_recently(self, days: float = 7.0) -> list[str]:
        return [n for n in PRESET_ORDER if self.now - self.tools_seen.get(n, 0.0) < days * 86400.0]


@dataclass
class Choices:
    presets: list[str] = field(default_factory=list)
    priority: str = "balanced"                              # cost | quality | speed | balanced
    routes: dict[str, str] = field(default_factory=dict)    # category → alias; absent = AI Routing
    aider_catch_all: str = DYNAMIC                          # alias, or "dynamic"
    declared: dict[str, tuple[float, int | None]] = field(default_factory=dict)  # alias → (quality, ctx)
    mode: str = "new"                                       # new | add | replace | over
    replace: str | None = None                              # mode=replace: which section

    def one_liner(self) -> str:
        parts = [PACKAGE_NAME, "rules", "init"]
        if self.presets:
            parts.append(f"--preset {','.join(self.presets)}")
        if self.mode != "add":
            parts.append(f"--priority {self.priority}")
            for cat in CATEGORIES:
                m = self.routes.get(cat)
                if m:
                    parts.append(f"--route {cat}={m}")
        if "aider" in self.presets:
            parts.append(f"--aider-catch-all {self.aider_catch_all}")
        if self.mode != "add":
            for alias, (q, ctx) in self.declared.items():
                parts.append(f"--declare {alias}={q:g}" + (f":{ctx}" if ctx else ""))
        if self.mode == "over":
            parts.append("--force")
        parts.append("--yes")
        return " ".join(parts)


class WizardError(ValueError):
    pass


NO_RULE = "no rule"      # what the dialogue calls `dynamic` while there is no Cloud API Key


# ── the file: sections, rendering, splicing ──

_MARK = re.compile(r"^# (?P<kind>>>>|<<<) "
                   r"(?P<what>preset: (?P<name>[\w-]+)(?: (?P<ver>\S+))?|by-category|your-rules)"
                   r"(?: (?P<params>\{.*\}))?\s*$")
_HEADER_TAG = f"written by `{PACKAGE_NAME} rules init`"


@dataclass
class Section:
    kind: str            # preset | by-category | your-rules
    name: str            # preset name, or the kind
    version: str
    params: dict
    start: int           # line index of the opening marker
    end: int             # line index of the closing marker

    @property
    def label(self) -> str:
        if self.kind == "preset":
            return f"preset: {self.name} {self.version}".rstrip()
        return {"by-category": "by category", "your-rules": "your own rules"}[self.kind]


def sections(text: str) -> list[Section]:
    out: list[Section] = []
    open_: Section | None = None
    for i, line in enumerate(text.split("\n")):
        m = _MARK.match(line)
        if not m:
            continue
        what = m.group("what")
        kind = "preset" if what.startswith("preset:") else what
        name = m.group("name") or kind
        if m.group("kind") == ">>>":
            try:
                params = json.loads(m.group("params") or "{}")
            except json.JSONDecodeError:
                params = {}
            open_ = Section(kind, name, m.group("ver") or "", params, i, i)
        elif open_ is not None and open_.name == name:
            open_.end = i
            out.append(open_)
            open_ = None
    return out


def section_labels(text: str) -> list[str | None]:
    """For each route item (in file order) the label of the section it sits in, so `rules` can head
    the lines. A route outside any section gets None."""
    secs = sections(text)
    labels: list[str | None] = []
    for i, line in enumerate(text.split("\n")):
        if re.match(r"^\s*- when:", line):
            inside = next((s for s in secs if s.start < i < s.end), None)
            labels.append(inside.label if inside else None)
    return labels


def section_edited(text: str, sec: Section) -> bool:
    """True when the section's body no longer matches the hash written with it (edited by hand)."""
    h = sec.params.get("hash")
    if not h:
        return False
    body = text.split("\n")[sec.start + 1:sec.end]
    return h != _body_hash(body)


def is_ours(text: str) -> bool:
    return _HEADER_TAG in text


def _body_hash(lines: list[str]) -> str:
    return hashlib.sha1("\n".join(lines).encode("utf-8")).hexdigest()[:10]


def _wrap(name: str, version: str, params: dict, body: list[str]) -> list[str]:
    params = {**params, "hash": _body_hash(body)}
    head = f"# >>> preset: {name} {version}".rstrip() + " " + json.dumps(params, ensure_ascii=False)
    return [head, *body, f"# <<< preset: {name}"]


def _use(ctx: Context, alias: str) -> str:
    """`use:` for an alias: its provider from the candidates (a declared model is ollama)."""
    if alias == DYNAMIC:
        return DYNAMIC
    c = ctx.candidate(alias)
    provider = c.provider if c else "ollama"
    return f"{{provider: {provider}, model: {alias}}}"


def _q(s: str) -> str:
    """A YAML double-quoted scalar for a regex (backslashes doubled)."""
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def render_preset(name: str, ctx: Context, ch: Choices) -> list[str]:
    """The lines of one preset section (inside `routes:`), markers included."""
    p = PRESETS[name]
    body: list[str] = []
    params: dict = {}
    if name == "plain":
        body += [f"  # {p.tool}: no rules needed. A request from your own code arrives as you wrote it, so",
                 "  # the category is read correctly and the rules by category below apply."]
    elif name == "continue":
        small = ctx.cheapest_local()
        body += ["  # Continue keeps its instructions in the system message, so what you type is read",
                 "  # correctly and the rules by category below apply to it. It also asks for a chat title",
                 "  # behind the scenes; that goes to the smallest installed model."]
        target = small.alias if small else DYNAMIC
        params["background"] = target
        body += [f"  - when: {{regex: {_q(p.fingerprint or '')}}}",
                 f"    use: {_use(ctx, target)}"]
    elif name == "open-webui":
        small = ctx.cheapest_local()
        body += ["  # Open WebUI sends requests of its own behind the scenes (chat titles, tags, follow-up",
                 "  # questions). You did not type them, so the smallest installed model answers them."]
        target = small.alias if small else DYNAMIC
        params["background"] = target
        body += [f"  - when: {{regex: {_q(p.fingerprint or '')}}}",
                 f"    use: {_use(ctx, target)}"]
    elif name == "aider":
        catch = ch.aider_catch_all or DYNAMIC
        params["catch_all"] = catch
        body += ["  # Aider pastes its format instructions into your own message, so the category cannot be",
                 "  # read there: `when: {category: ...}` never matches an Aider request. These rules go by",
                 "  # text patterns instead. Aider also wants every answer as \"the filename, then the whole",
                 f"  # file in a code block\". Measured with Aider {p.version}, qwen2.5-coder:3b,",
                 "  # qwen2-math:7b and gemma3:4b could not keep that format, so everything but two chores",
                 "  # goes to one model that can. Change `model:` on the last rule to swap it."]
        body += ["  # The next two rules carry Aider's fingerprint in a lookahead, so they only ever see",
                 "  # Aider's requests; a sum or a translation typed elsewhere follows the rules by",
                 "  # category."]
        if ctx.candidate(AIDER_ARITHMETIC_MODEL):
            body += [f"  - when: {{regex: {_q(AIDER_ARITHMETIC_REGEX)}}}   # arithmetic (Aider only)",
                     f"    use: {_use(ctx, AIDER_ARITHMETIC_MODEL)}"]
        else:
            body += [f"  # arithmetic: install {AIDER_ARITHMETIC_MODEL} (ollama pull) and run "
                     f"`{PACKAGE_NAME} rules update aider` to keep it on this machine"]
        if ctx.candidate(AIDER_TRANSLATION_MODEL):
            cond = f"{{regex: {_q(AIDER_TRANSLATION_REGEX)}, max_input_tokens: {AIDER_FIRST_TURN_TOKENS}}}"
            body += [f"  - when: {cond}   # translation, first turn only (Aider only)",
                     f"    use: {_use(ctx, AIDER_TRANSLATION_MODEL)}"]
        else:
            body += [f"  # translation: install {AIDER_TRANSLATION_MODEL} (ollama pull) and run "
                     f"`{PACKAGE_NAME} rules update aider` to keep it on this machine"]
        body += [f"  - when: {{regex: {_q(p.fingerprint or '')}}}                        "
                 "# everything else from Aider",
                 f"    use: {_use(ctx, catch)}"]
    return _wrap(name, p.version, params, body)


def render_by_category(ctx: Context, ch: Choices) -> list[str]:
    body = ["  # Where each kind of request goes (after your own rules above). A fixed model answers",
            "  # without asking the cloud and ignores your priority; a category with no rule here is",
            "  # AI Routing (the `fallback` below)."]
    dyn = []
    for cat in CATEGORIES:
        alias = ch.routes.get(cat)
        if not alias or alias == DYNAMIC:
            dyn.append(cat)
            continue
        body += [f"  - when: {{category: {cat}}}", f"    use: {_use(ctx, alias)}"]
    if dyn:
        body.append(f"  # {', '.join(dyn)} → AI Routing")
    params = {"priority": ch.priority, "hash": _body_hash(body)}
    return [f"# >>> by-category {json.dumps(params)}", *body, "# <<< by-category"]


# Commented `models:` templates written into every file: someone adding a model the cloud has not
# measured should be able to uncomment a line instead of looking the format up. The four vendors are
# the ones in the measured table, so they inherit the request shape and need only a price; a vendor
# outside the table has to say `backend` (and `base_url` for openai_compat) itself. The OSS names must
# be real Ollama tags that are *not* in the measured table (declaring a measured model is an error;
# tests/test_rules_wizard.py checks these names against the shipped models.json).
DECLARED_HEADER = [
    "# Models the cloud has not measured, with your own quality estimate (1-10). The router uses that",
    "# number in place of a measured accuracy, and `explain` says so on every pick. Remove the leading",
    "# `# ` from the lines you want. A declaration only has an effect when the model can actually run:",
    "# a local one must be installed (`ollama pull`), a commercial one needs a key for its vendor",
    f"# (`{PACKAGE_NAME} providers set <vendor>`). `{PACKAGE_NAME} rules check` tells you which is missing.",
]
DECLARED_EXAMPLES = [
    "#   # --- open-source models you run yourself (cost is compute, so no `price`) ---",
    "#   - ref: {provider: ollama, model: my-finetune:latest}   # your own fine-tune",
    "#     quality: 7                                           # 1-10, your estimate",
    "#     context_window: 32000                                # optional, for the length guard",
    "#   - ref: {provider: ollama, model: gemma3:12b}",
    "#     quality: 6",
    "#   - ref: {provider: ollama, model: mistral-nemo:12b}",
    "#     quality: 7",
    "#   - ref: {provider: ollama, model: deepseek-r1:8b}",
    "#     quality: 7",
    "#   - ref: {provider: ollama, model: llama3.3:70b}",
    "#     quality: 8",
    "#   - ref: {provider: ollama, model: mixtral:8x7b}",
    "#     quality: 7",
    "#   # --- commercial models (cost is real money, so `price` is required: USD per 1M tokens) ---",
    "#   # These four vendors are in the measured table, so the request shape is taken from it and the",
    "#   # key comes from `providers set openai` / `anthropic` / `google` / `xai`. Write the vendor's own",
    "#   # model name, and its published prices.",
    "#   - ref: {provider: openai, model: gpt-x-new}",
    "#     quality: 9",
    "#     price: {input: 2.50, output: 10.00}",
    "#     context_window: 400000",
    "#   - ref: {provider: anthropic, model: claude-x-new}",
    "#     quality: 9",
    "#     price: {input: 3.00, output: 15.00}",
    "#     context_window: 200000",
    "#   - ref: {provider: google, model: gemini-x-new}",
    "#     quality: 8",
    "#     price: {input: 0.30, output: 2.50}",
    "#     context_window: 1000000",
    "#   - ref: {provider: xai, model: grok-x-new}",
    "#     quality: 8",
    "#     price: {input: 3.00, output: 15.00}",
    "#     context_window: 2000000",
    "#   # --- a vendor the table does not know: say how to call it ---",
    "#   - ref: {provider: mistral, model: large-3}",
    "#     quality: 8",
    "#     price: {input: 2.00, output: 6.00}",
    "#     backend: openai_compat                               # responses | openai_compat | messages",
    "#     base_url: https://api.mistral.ai/v1                  # openai_compat needs this",
]
DECLARED_TEMPLATE = [*DECLARED_HEADER, "# models:", *DECLARED_EXAMPLES]

YOUR_RULES = [
    "# >>> your-rules",
    "  # Your own rules go here. Other conditions (remove the leading `# ` to enable one):",
    f'  # - when: {{regex: {_q(TRANSLATION_REGEX)}}}        # the last user message matches a regex',
    f"  #   use: {{provider: ollama, model: {AIDER_TRANSLATION_MODEL}}}",
    "  # - when: {min_input_tokens: 4000}              # long inputs only",
    "  #   use: {provider: ollama, model: qwen3:8b}",
    "  # - when: {priority: {speed: {min: 5}}}         # when the caller asks for speed",
    "  #   use: dynamic                                # ... and AI Routing picks the model",
    "# <<< your-rules",
]
# the comment at the top of the by-category section says where it sits


def _header(ch: Choices) -> list[str]:
    day = time.strftime("%Y-%m-%d")
    return [
        f"# routing_rules.yaml — {_HEADER_TAG} on {day}. Edit freely: the daemon re-reads it on save.",
        f"# `{PACKAGE_NAME} rules` shows how the daemon reads it. Reference: "
        f"{DOCS_URL}/dev/api_reference/static_routing",
        "#",
        "# Rules are tried top-down; the first match wins. A section marked `>>> preset` was written from",
        f"# a measured preset: `{PACKAGE_NAME} rules update <name>` replaces it when a newer one ships.",
        "",
    ]


def _tail(ch: Choices, *, fallback: str = DYNAMIC, extra: list[str] | None = None) -> list[str]:
    pri = PRIORITY_PRESETS[PRIORITY_ANSWERS[ch.priority]]
    lines = [
        "",
        "# When no rule matches: `dynamic` (AI Routing) or a fixed model such as "
        "{provider: ollama, model: qwen3:8b}",
        f"fallback: {fallback}",
        "",
        "# The User Priority used when a request does not send one (three integers, sum 10)."
        + (f" From your answer: {ch.priority}." if ch.priority != "balanced" else ""),
        f"default_priority: {{quality: {pri.quality}, cost: {pri.cost}, speed: {pri.speed}}}",
    ]
    if ch.declared:
        lines += ["", "# Models the cloud has not measured, with your own quality estimate (1-10). The",
                  "# router uses that number in place of a measured accuracy; `explain` says so.",
                  "models:"]
        for alias, (q, ctx_len) in ch.declared.items():
            lines.append(f"  - ref: {{provider: ollama, model: {alias}}}")
            lines.append(f"    quality: {q:g}")
            if ctx_len:
                lines.append(f"    context_window: {ctx_len}")
        # the file declares something already: keep the explanation and the examples, without a second
        # `models:` line (the real one is right above)
        lines += ["", *DECLARED_HEADER, "# More you could add under the `models:` above:",
                  *DECLARED_EXAMPLES]
    else:
        lines += ["", *DECLARED_TEMPLATE]
    lines += ["# constraints:", "#   allow: [\"ollama/*\"]                 # only these may be chosen",
              "#   deny: [\"ollama/gemma3:270m\"]"]
    if extra:
        lines += ["", *extra]
    return lines


def render_file(ctx: Context, ch: Choices, *, your_rules: list[str] | None = None,
                fallback: str = DYNAMIC, extra_tail: list[str] | None = None) -> str:
    """A complete file from the choices. `your_rules` replaces the commented example section (used when
    an existing file's own routes are carried over)."""
    blocks: list[list[str]] = []
    for name in PRESET_ORDER:
        if name in ch.presets:
            blocks.append(render_preset(name, ctx, ch))
    blocks.append(your_rules or YOUR_RULES)       # your own rules come before the category defaults
    blocks.append(render_by_category(ctx, ch))
    items = sum(1 for b in blocks for ln in b if re.match(r"^\s*- when:", ln))
    lines = _header(ch) + (["routes:"] if items else ["routes: []     # no rule yet (the sections below "
                                                         "are comments until one is written)"])
    for b in blocks:
        lines += b
    lines += _tail(ch, fallback=fallback, extra=extra_tail)
    return "\n".join(lines) + "\n"


def validate(text: str) -> Rules:
    """The daemon's own reading of the text; raises on anything it would not accept."""
    data = yaml.safe_load(text)
    if data is None:
        data = {}
    return Rules.model_validate(data)


def replace_section(text: str, sec: Section, block: list[str]) -> str:
    lines = text.split("\n")
    return "\n".join(lines[:sec.start] + block + lines[sec.end + 1:])


def insert_preset(text: str, block: list[str]) -> str:
    """Add a preset section to a file this command wrote: before your own rules and the category
    section, so the tool's own rules run first (a tool's fingerprint is more specific than a category)."""
    lines = text.split("\n")
    secs = sections(text)
    anchor = next((s for s in secs if s.kind in ("your-rules", "by-category")), None)
    if anchor is None:
        raise WizardError("the file has no section markers to add to")
    out = lines[:anchor.start] + block + lines[anchor.start:]
    # a file written with no rule at all says `routes: []`; the first rule added turns it into a list
    if any(re.match(r"^\s*- when:", ln) for ln in out):
        out = ["routes:" if ln.startswith("routes: []") else ln for ln in out]
    return "\n".join(out)


def carry_over(text: str) -> tuple[list[str], str, list[str]]:
    """A file not written by this command, re-expressed as a `your-rules` section (its routes dumped
    back out), plus its fallback and the rest (models / constraints / default_priority) as a tail.
    Comments are lost, which the caller says; the original is kept as .bak."""
    validate(text)
    data = yaml.safe_load(text) or {}
    body = ["# >>> your-rules", "  # Your rules from the previous file (its comments were not kept)."]
    for item in data.get("routes") or []:
        dumped = yaml.safe_dump([item], default_flow_style=None, allow_unicode=True, sort_keys=False,
                                width=200).rstrip("\n").split("\n")
        body += [("  " + ln) for ln in dumped]
    body.append("# <<< your-rules")
    fb = data.get("fallback", DYNAMIC)
    fallback = DYNAMIC if fb == DYNAMIC else yaml.safe_dump(fb, default_flow_style=True).strip()
    extra: list[str] = []
    for key in ("models", "constraints"):
        if data.get(key):
            extra += yaml.safe_dump({key: data[key]}, default_flow_style=None, allow_unicode=True,
                                    sort_keys=False, width=200).rstrip("\n").split("\n")
    return body, fallback, extra


def _declared_in(text: str) -> dict[str, tuple[float, int | None]]:
    try:
        data = yaml.safe_load(text) or {}
    except yaml.YAMLError:
        return {}
    out = {}
    for m in data.get("models") or []:
        ref = (m or {}).get("ref") or {}
        if ref.get("model"):
            out[str(ref["model"])] = (float(m.get("quality", 5)), m.get("context_window"))
    return out


def routes_in(text: str) -> dict[str, str]:
    """category → model alias of the `when: {category: X}` routes in a file (defaults when re-run)."""
    try:
        rules = validate(text)
    except Exception:
        return {}
    out: dict[str, str] = {}
    for r in rules.routes:
        if r.when.category is not None and r.when.regex is None:
            cat = str(r.when.category)
            out.setdefault(cat, DYNAMIC if r.use == DYNAMIC else r.use.model)
    return out


def preset_in(text: str | None, name: str) -> Section | None:
    if not text:
        return None
    return next((s for s in sections(text) if s.kind == "preset" and s.name == name), None)


# ── the dialogue ──

Ask = Callable[[str], str]
Out = Callable[[str], None]

_PROMPT = re.compile(r"^(?P<prefix>.*?)\[(?P<default>[^\]]*)\] $")


def _getch() -> str:
    """One key from the terminal, no echo (Unix: termios; Windows: msvcrt)."""
    if sys.platform == "win32":
        import msvcrt
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):     # a function / arrow key: two codes, ignored
            msvcrt.getwch()
            return ""
        return ch
    import termios
    import tty
    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":                  # an escape sequence (arrow keys): read and drop the rest
            sys.stdin.read(2)
            return ""
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def terminal_ask(prompt: str) -> str:
    """`input()` for a terminal where the default in `[...]` is replaced by what is typed, so the
    brackets always show the answer that Enter would give. Backspace edits,
    Enter accepts, Ctrl-C quits. Prompts without a trailing `[default] ` use plain input()."""
    m = _PROMPT.match(prompt)
    if m is None or not sys.stdin.isatty():
        return input(prompt)
    prefix, default = m.group("prefix"), m.group("default")
    buf = ""

    def draw() -> None:
        sys.stdout.write(f"\r\x1b[2K{prefix}[{buf or default}]")
        sys.stdout.flush()

    draw()
    try:
        while True:
            ch = _getch()
            if ch in ("\r", "\n"):
                sys.stdout.write("\n")
                sys.stdout.flush()
                return buf or default
            if ch == "\x03":
                raise KeyboardInterrupt
            if ch == "\x04" and not buf:
                raise EOFError
            if ch in ("\x7f", "\x08"):
                buf = buf[:-1]
            elif ch and ch.isprintable():
                buf += ch
            draw()
    except (KeyboardInterrupt, EOFError):
        sys.stdout.write("\n")
        sys.stdout.flush()
        raise


def _numbers(answer: str, n: int) -> list[int] | None:
    """'2 4' → [2, 4]; invalid → None."""
    picks = []
    for tok in answer.replace(",", " ").split():
        if not tok.isdigit() or not 1 <= int(tok) <= n:
            return None
        if int(tok) not in picks:
            picks.append(int(tok))
    return picks


class Wizard:
    """The questions, in order, against a Context; `ask` returns the typed line (EOF / Ctrl-C → None
    from run()). All output is English (the CLI has no i18n)."""

    def __init__(self, ctx: Context, ask: Ask, out: Out):
        self.ctx, self.ask, self.out = ctx, ask, out
        self.take_all = False
        # on a terminal the answered prompt line is rewritten as "> 4  AI Routing", so what was chosen
        # stands where "[1]" stood; elsewhere the same text goes on its own line
        self.tty = out is print and sys.stdout.isatty() and sys.stdin.isatty()
        self._prompted = False

    # one question; None = aborted
    def _ask(self, prompt: str, default: str) -> str | None:
        self._prompted = False
        if self.take_all:
            return default
        try:
            ans = self.ask(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            self.out("")
            return None
        self._prompted = True
        if ans.lower() == "all":
            self.take_all = True
            return default
        return ans or default

    def _echo(self, prompt: str, answer: str, label: str) -> None:
        """Show what the answer meant: the prompt line rewritten on a terminal, a line of its own
        otherwise (and when `all` skipped the prompt)."""
        prefix = prompt.split("[", 1)[0]
        if self._prompted and self.tty:
            print(f"\x1b[1A\x1b[2K{prefix}{answer}  {label}")
        else:
            self.out(f"{prefix}{answer}  {label}")

    def _pick_many(self, prompt: str, n: int, default: list[int],
                   labels: list[str] | None = None) -> list[int] | None:
        while True:
            ans = self._ask(prompt, " ".join(str(d) for d in default))
            if ans is None:
                return None
            picks = _numbers(ans, n)
            if picks:
                if labels:
                    self._echo(prompt, " ".join(str(p) for p in picks),
                               ", ".join(labels[p - 1] for p in picks))
                return picks
            self.out(f"   {WARN} type numbers between 1 and {n}, separated by spaces")

    def _pick_one(self, prompt: str, n: int, default: int, labels: list[str] | None = None) -> int | None:
        while True:
            ans = self._ask(prompt, str(default))
            if ans is None:
                return None
            picks = _numbers(ans, n)
            if picks and len(picks) == 1:
                if labels:
                    self._echo(prompt, str(picks[0]), labels[picks[0] - 1])
                return picks[0]
            self.out(f"   {WARN} type one number between 1 and {n}")

    def run(self) -> Choices | None:
        ctx, out = self.ctx, self.out
        ch = Choices()
        existing = ctx.existing_text
        if existing is not None:
            mode = self._mode(existing)
            if mode is None:
                return None
            ch.mode, ch.replace = mode
            if ch.mode == "replace":
                return self._replace_flow(ch, existing)
            if ch.mode == "add":
                return self._add_flow(ch, existing)
        out("Let's write your routing rules. Two questions, then one choice per category.")
        out("(Enter takes the default shown. Ctrl-C to quit.)")
        out("")
        if ctx.backend_note:
            out(f"{WARN} {ctx.backend_note}")
            out("")
        presets = self._ask_tools(default=self._default_tools(existing))
        if presets is None:
            return None
        ch.presets = presets
        pri = self._ask_priority(default=self._default_priority(existing))
        if pri is None:
            return None
        ch.priority = pri
        if "aider" in ch.presets:
            catch = self._ask_aider(ch, default=self._default_catch_all(existing))
            if catch is None:
                return None
            ch.aider_catch_all = catch
        routes = self._ask_categories(ch, defaults=routes_in(existing) if existing else {})
        if routes is None:
            return None
        ch.routes = routes
        if existing:
            ch.declared.update({a: v for a, v in _declared_in(existing).items() if a in ch.routes.values()})
        return ch

    # ── pieces ──

    def _mode(self, existing: str) -> tuple[str, str | None] | None:
        secs = [s for s in sections(existing) if s.kind != "your-rules"]
        try:
            n = len(validate(existing).routes)
            what = f"{n} rule(s)"
        except Exception:
            what = "it could not be read"
        self.out(f"{self.ctx.rules_path} is already there ({what}).")
        self.out("   1) Add a section for a tool, keep the rest   (default)")
        self.out("   2) Replace one section" + ("" if secs else "   (none to replace)"))
        self.out("   3) Start over (the current file is kept as routing_rules.yaml.bak)")
        while True:
            pick = self._pick_one("> [1] ", 3, 1,
                                  labels=["add a section", "replace one section", "start over"])
            if pick is None:
                return None
            if pick == 2 and not secs:
                self.out(f"   {WARN} this file has no preset sections; choose 1 or 3")
                continue
            break
        self.out("")
        if pick == 1:
            return ("add", None)
        if pick == 3:
            return ("over", None)
        self.out("Which section?")
        for i, s in enumerate(secs, 1):
            self.out(f"   {i}) {s.label}")
        which = self._pick_one("> [1] ", len(secs), 1, labels=[s.label for s in secs])
        if which is None:
            return None
        self.out("")
        s = secs[which - 1]
        return ("replace", s.name if s.kind == "preset" else "by-category")

    def _default_tools(self, existing: str | None) -> list[str]:
        return [n for n in self.ctx.seen_recently() if preset_in(existing, n) is None]

    def _default_priority(self, existing: str | None) -> str:
        if existing:
            bc = next((s for s in sections(existing) if s.kind == "by-category"), None)
            if bc and bc.params.get("priority") in PRIORITY_ANSWERS:
                return bc.params["priority"]
        return "balanced"

    def _default_catch_all(self, existing: str | None) -> str | None:
        sec = preset_in(existing, "aider") if existing else None
        return sec.params.get("catch_all") if sec else None

    def _ask_tools(self, *, default: list[str]) -> list[str] | None:
        out = self.out
        out("1/2  Which tools will send requests? (numbers, space-separated)")
        for i, name in enumerate(PRESET_ORDER, 1):
            out(f"   {i}) {PRESETS[name].tool}")
        out("   5) Others")
        seen = self.ctx.seen_recently()
        if seen:
            nums = [PRESET_ORDER.index(n) + 1 for n in seen]
            out(f"  Seen in the last 7 days: {', '.join(str(n) for n in nums)}")
        dflt = [PRESET_ORDER.index(n) + 1 for n in default] or [1]
        names = [PRESETS[n].tool for n in PRESET_ORDER] + ["Others"]
        picks = self._pick_many(f"> [{' '.join(str(d) for d in dflt)}] ", 5, dflt, labels=names)
        if picks is None:
            return None
        out("")
        chosen = [PRESET_ORDER[p - 1] for p in picks if p <= 4]
        if 5 in picks:
            out("  Others: no tool-specific section is written. If the tool adds text of its own to your")
            out("  requests, a rule on a phrase only it sends keeps its requests apart — see")
            out(f"  {DOCS_URL}/dev/api_reference/static_routing")
            out("")
        return chosen

    def _ask_priority(self, *, default: str) -> str | None:
        out = self.out
        out("2/2  If you had to choose, which matters more?")
        texts = {"cost": "hand what it can to a model on this machine",
                 "quality": "when in doubt, send it to the strongest model you have",
                 "speed": "keep the wait short",
                 "balanced": "weigh all three the same way the built-in default does"}
        order = ["cost", "quality", "speed", "balanced"]
        for i, key in enumerate(order, 1):
            w = PRIORITY_PRESETS[PRIORITY_ANSWERS[key]]
            out(f"   {i}) {key.capitalize():9s}{texts[key]:58s}(quality {w.quality} / cost {w.cost} / "
                f"speed {w.speed})")
        dflt = order.index(default) + 1 if default in order else 1
        pick = self._pick_one(f"> [{dflt}] ", 4, dflt, labels=["Cost", "Quality", "Speed", "Balanced"])
        if pick is None:
            return None
        out("")
        return order[pick - 1]

    def _aider_options(self, ch: Choices) -> list[tuple[str, str]]:
        """(alias | dynamic, note) in the order shown; the first is the default: the strongest API
        model with a key (it kept Aider's format here), else the biggest local model."""
        ctx = self.ctx
        opts: list[tuple[str, str]] = []
        api = max(ctx.commercial, key=lambda c: c.size) if ctx.commercial else None
        big_local = max(ctx.local, key=lambda c: c.size) if ctx.local else None
        if api is not None:
            note = AIDER_MEASURED.get(api.alias, "an API model")
            opts.append((api.alias, f"{api.time_note('CODE')}; {note}"))
        if big_local is not None:
            note = AIDER_MEASURED.get(big_local.alias, "not measured with Aider's format")
            opts.append((big_local.alias, f"on this machine — {big_local.time_note('CODE')}; {note}"))
        opts.append((DYNAMIC, "AI Routing: with the category stuck at GENERAL it lands on a strong model "
                              "anyway, and spends one monthly request each time"))
        return opts

    def _ask_aider(self, ch: Choices, *, default: str | None) -> str | None:
        out = self.out
        out("  Aider works differently from the other tools.")
        out("")
        out("  📎 Aider pastes its format instructions into your own message, so the category")
        out("     cannot be read there — `when: {category: CODE}` never matches. Aider's")
        out("     requests are routed by text patterns instead.")
        out("  ✍️  Aider wants every answer as \"the filename, then the whole file in a code block\".")
        out("     Measured here, only qwen3:8b and gpt-6.1-sol kept that format: qwen2.5-coder:3b")
        out("     used its headings as filenames, qwen2-math:7b copied the example out of Aider's")
        out("     own instructions, and gemma3:4b broke once the chat grew. Splitting code work")
        out("     across small models therefore buys nothing — they cannot return an answer")
        out("     Aider can apply.")
        out(f"  🧮 So this preset keeps two chores on this machine — arithmetic → {AIDER_ARITHMETIC_MODEL},")
        out(f"     translation → {AIDER_TRANSLATION_MODEL} (first turn only) — and sends everything else,")
        out("     your code work included, to one model.")
        out("")
        out("  Which model should that one be?")
        opts = self._aider_options(ch)
        dflt = 1
        if default:
            dflt = next((i for i, o in enumerate(opts, 1) if o[0] == default), 1)
        for i, (alias, note) in enumerate(opts, 1):
            label = "AI Routing" if alias == DYNAMIC else alias
            out(f"   {i}) {label:16s} {'⭐ recommended — ' if i == dflt else ''}{note}")
        pick = self._pick_one(f"  > [{dflt}] ", len(opts), dflt,
                              labels=["AI Routing" if a == DYNAMIC else a for a, _ in opts])
        if pick is None:
            return None
        out("")
        return opts[pick - 1][0]

    def _ask_categories(self, ch: Choices, *, defaults: dict[str, str]) -> dict[str, str] | None:
        out, ctx = self.out, self.ctx
        out("Now, where should each kind of request go?")
        out("")
        if ctx.has_cloud:
            out("  ⚡ A fixed model decides in milliseconds and spends none of your monthly requests.")
            out("  🔒 A fixed model ignores your priority — the same model answers every request.")
            out("  🎯 AI Routing picks per request: what fits this kind of request at your priority.")
            out("  🔄 AI Routing follows new measurements, and models you install later.")
            out("  🛟  AI Routing falls back to a runner-up if the chosen model fails.")
            out("")
            out("  Defaults are what AI Routing would pick at your priority.")
        else:
            out("  Pick a model for the kinds you care about; the cheapest model answers the rest.")
            out(f"  (With a free Cloud API Key, AI Routing picks per request instead: {DOCS_URL}/dev/keys)")
            out("")
        out("  (Enter for each, or `all` to take all the defaults.)")
        out("")
        # without a key there is no ranking to show, so every usable model is offered, smallest first,
        # and `dynamic` is named for what it does then
        dyn_label = "AI Routing" if ctx.has_cloud else NO_RULE
        labels = {DYNAMIC: dyn_label, "__other__": "another model"}
        pri = PRIORITY_PRESETS[PRIORITY_ANSWERS[ch.priority]].model_dump()
        routes: dict[str, str] = {}
        for cat in CATEGORIES:
            opts: list[tuple[str, str]] = []
            if ctx.has_cloud:
                ranked, why = ctx.recommend(cat, pri)
                shown = [a for a in ranked if ctx.candidate(a)][:3]
                for i, alias in enumerate(shown):
                    c = ctx.candidate(alias)
                    assert c is not None
                    head = "fixed to AI Routing's pick today" if i == 0 else "fixed; ranked next"
                    opts.append((alias, f"{head} — {c.time_note(cat)}"))
                opts.append((DYNAMIC, "picks per request, every time (see above)"))
            else:
                why = ""
                by_size = sorted(ctx.candidates, key=lambda c: (not c.local, c.size, c.alias))
                shown = [c.alias for c in by_size]
                opts += [(c.alias, c.time_note(cat)) for c in by_size]
                opts.append((DYNAMIC, "the cheapest model answers"))
            if ctx.unmeasured:
                opts.append(("__other__", "another installed model we have not measured"))
            # the default: AI Routing, unless "cost" and the pick is a local model (fixing a model is a
            # cost / determinism play; for quality and speed, choosing per request is the answer)
            dflt = len(shown) + 1
            if ctx.has_cloud and ch.priority == "cost" and shown and ctx.candidate(shown[0]).local:
                dflt = 1
            prev = defaults.get(cat)
            if prev:
                dflt = next((i for i, o in enumerate(opts, 1) if o[0] == prev), dflt)
            out(f"  {cat}  — {CATEGORY_HINT[cat]}")
            mark = "⭐ recommended — " if ctx.has_cloud else "(default) "
            for i, (alias, note) in enumerate(opts, 1):
                out(f"   {i}) {labels.get(alias, alias):18s} {mark if i == dflt else ''}{note}")
            if why and shown:
                short = why if len(why) <= 120 else why[:120].rsplit(" ", 1)[0] + " …"
                out(f"      why #1: {short}")
            pick = self._pick_one(f"  > [{dflt}] ", len(opts), dflt,
                                  labels=[labels.get(a, a) for a, _ in opts])
            if pick is None:
                return None
            alias = opts[pick - 1][0]
            if alias == "__other__":
                alias = self._ask_declared(ch)
                if alias is None:
                    return None
            if alias != DYNAMIC:
                routes[cat] = alias
            out("")
        return routes

    def _ask_declared(self, ch: Choices) -> str | None:
        out, ctx = self.out, self.ctx
        out("  Installed models the tables do not know:")
        for i, alias in enumerate(ctx.unmeasured, 1):
            out(f"   {i}) {alias}")
        pick = self._pick_one("  > [1] ", len(ctx.unmeasured), 1, labels=list(ctx.unmeasured))
        if pick is None:
            return None
        alias = ctx.unmeasured[pick - 1]
        if alias in ch.declared:
            return alias
        while True:
            q = self._ask("  Its quality, 1 (weak) to 10 (best you know), your own estimate: [7] ", "7")
            if q is None:
                return None
            try:
                qv = float(q)
                if 1 <= qv <= 10:
                    break
            except ValueError:
                pass
            out(f"   {WARN} a number from 1 to 10")
        c = self._ask("  Its context window in tokens, if you know it (Enter to skip): ", "")
        if c is None:
            return None
        ctx_len = int(c) if c.strip().isdigit() else None
        ch.declared[alias] = (qv, ctx_len)
        out(f"  {OK} {alias} will be declared with quality {qv:g} (the router treats that as its accuracy)")
        return alias

    def _add_flow(self, ch: Choices, existing: str) -> Choices | None:
        out = self.out
        ch.priority = self._default_priority(existing)
        have = {s.name for s in sections(existing) if s.kind == "preset"}
        presets = self._ask_tools(default=[n for n in self.ctx.seen_recently() if n not in have])
        if presets is None:
            return None
        new = [n for n in presets if n not in have]
        if not new:
            out(f"{WARN} every tool you picked already has a section — nothing to add "
                "(choose 2 to replace one, or 3 to start over)")
            return None
        ch.presets = new
        if "aider" in new:
            catch = self._ask_aider(ch, default=None)
            if catch is None:
                return None
            ch.aider_catch_all = catch
        return ch

    def _replace_flow(self, ch: Choices, existing: str) -> Choices | None:
        ch.priority = self._default_priority(existing)
        if ch.replace == "by-category":
            pri = self._ask_priority(default=ch.priority)
            if pri is None:
                return None
            ch.priority = pri
            routes = self._ask_categories(ch, defaults=routes_in(existing))
            if routes is None:
                return None
            ch.routes = routes
            ch.declared.update({a: v for a, v in _declared_in(existing).items() if a in ch.routes.values()})
            return ch
        ch.presets = [ch.replace or ""]
        if ch.replace == "aider":
            catch = self._ask_aider(ch, default=self._default_catch_all(existing))
            if catch is None:
                return None
            ch.aider_catch_all = catch
        return ch


# ── applying the choices ──


@dataclass
class Draft:
    """What `apply` is about to do, for the confirmation screen and for --print."""
    text: str
    lines: list[str]        # the summary shown before writing
    backup: bool = False
    lost_comments: bool = False


def _summary(ctx: Context, ch: Choices, text: str) -> list[str]:
    lines = [f"This goes to {ctx.rules_path}", ""]
    for name in PRESET_ORDER:
        if name not in ch.presets:
            continue
        p = PRESETS[name]
        lines.append(f"  [preset: {name} {p.version}]".replace(" ]", "]"))
        if name in ("open-webui", "continue"):
            small = ctx.cheapest_local()
            target = small.alias if small else DYNAMIC
            what = "background requests (titles, tags)" if name == "open-webui" else "chat-title requests  "
            lines.append(f"    {what}   → {_use_label(ctx, target)}")
        elif name == "aider":
            if ctx.candidate(AIDER_ARITHMETIC_MODEL):
                lines.append("    arithmetic                           → "
                             + _use_label(ctx, AIDER_ARITHMETIC_MODEL))
            if ctx.candidate(AIDER_TRANSLATION_MODEL):
                lines.append("    translation (first turn only)        → "
                             + _use_label(ctx, AIDER_TRANSLATION_MODEL))
            lines.append(f"    everything else from Aider           → {_use_label(ctx, ch.aider_catch_all)}")
        else:
            lines.append(f"    {p.summary}")
    if ch.mode in ("new", "over") or ch.replace == "by-category":
        lines.append("  [by category]")
        fixed = [(c, ch.routes[c]) for c in CATEGORIES if ch.routes.get(c)]
        dyn = [c for c in CATEGORIES if not ch.routes.get(c)]
        for cat, alias in fixed:
            lines.append(f"    {cat:8s} → {_use_label(ctx, alias)}")
        rest = "AI Routing" if ctx.has_cloud else "the cheapest model (AI Routing with a Cloud API Key)"
        if dyn:
            lines.append(f"    {', '.join(dyn)} → {rest}")
        pri = PRIORITY_PRESETS[PRIORITY_ANSWERS[ch.priority]]
        lines.append(f"  fallback: {rest}")
        lines.append(f"  default priority: q={pri.quality} c={pri.cost} s={pri.speed}   "
                     f"(from \"{ch.priority}\")")
    if "aider" in ch.presets and ch.routes.get("CODE") and ch.routes["CODE"] != ch.aider_catch_all:
        lines += ["", f"{WARN} Your CODE choice ({ch.routes['CODE']}) is not used for Aider: measured here, "
                      "small models could not follow Aider's file format, so Aider's requests go to "
                      f"{_use_label(ctx, ch.aider_catch_all)} instead."]
    return lines


def _use_label(ctx: Context, alias: str) -> str:
    if alias == DYNAMIC:
        return "AI Routing"
    c = ctx.candidate(alias)
    return f"{c.provider}/{alias}" if c else f"ollama/{alias}"


def build(ctx: Context, ch: Choices) -> Draft:
    """The text to write for the choices, against the existing file (mode)."""
    existing = ctx.existing_text
    for alias in [*ch.routes.values(), ch.aider_catch_all]:
        if alias and alias != DYNAMIC and ctx.candidate(alias) is None and alias not in ch.declared:
            raise WizardError(f"{alias} is not installed here (and not declared), so a rule naming it "
                              "would never run — nothing was written")
    for name in ch.presets:
        if name not in PRESETS:
            raise WizardError(f"unknown preset {name!r} (choose from {', '.join(PRESET_ORDER)})")
    if ch.mode == "add" and existing:
        if not is_ours(existing):
            raise WizardError("this file was not written by this command, so a section cannot be added "
                              "to it in place — choose 3 (start over) to carry its rules into a new file")
        text = existing
        for name in PRESET_ORDER:
            if name in ch.presets and preset_in(text, name) is None:
                text = insert_preset(text, render_preset(name, ctx, ch))
        validate(text)
        return Draft(text, _summary(ctx, ch, text))
    if ch.mode == "replace" and existing and ch.replace:
        secs = sections(existing)
        if ch.replace == "by-category":
            sec = next((s for s in secs if s.kind == "by-category"), None)
            block = render_by_category(ctx, ch)
        else:
            sec = next((s for s in secs if s.kind == "preset" and s.name == ch.replace), None)
            block = render_preset(ch.replace, ctx, ch)
        if sec is None:
            raise WizardError(f"no section {ch.replace!r} in {ctx.rules_path}")
        text = replace_section(existing, sec, block)
        if ch.declared:
            text = _ensure_declared(text, ch)
        validate(text)
        return Draft(text, _summary(ctx, ch, text))
    # new / over
    your, fallback, extra = (None, DYNAMIC, None)
    lost = False
    if existing and ch.mode == "over" and not is_ours(existing):
        try:
            your, fallback, extra = carry_over(existing)
            lost = True
        except Exception:
            your = None     # unreadable: nothing to carry; the .bak keeps it
    text = render_file(ctx, ch, your_rules=your, fallback=fallback, extra_tail=extra)
    validate(text)
    return Draft(text, _summary(ctx, ch, text), backup=bool(existing), lost_comments=lost)


def _ensure_declared(text: str, ch: Choices) -> str:
    """When a replaced section names a newly declared model, append it to `models:`."""
    data = yaml.safe_load(text) or {}
    have = {((m or {}).get("ref") or {}).get("model") for m in data.get("models") or []}
    new = {a: v for a, v in ch.declared.items() if a not in have}
    if not new:
        return text
    lines = [] if data.get("models") else ["", "models:"]
    for alias, (q, ctx_len) in new.items():
        lines += [f"  - ref: {{provider: ollama, model: {alias}}}", f"    quality: {q:g}"]
        if ctx_len:
            lines.append(f"    context_window: {ctx_len}")
    if data.get("models"):
        # append after the existing list: find the `models:` line and its last indented line
        out = text.split("\n")
        i = next(i for i, ln in enumerate(out) if ln.startswith("models:"))
        j = i + 1
        while j < len(out) and (out[j].startswith(" ") or not out[j].strip()):
            j += 1
        return "\n".join(out[:j] + lines + out[j:])
    return text.rstrip("\n") + "\n" + "\n".join(lines) + "\n"


def write(ctx: Context, plan: Draft, *, out: Out) -> int:
    path = ctx.rules_path
    path.parent.mkdir(parents=True, exist_ok=True)
    if plan.backup and path.exists():
        bak = path.with_suffix(".yaml.bak")
        bak.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        out(f"   the previous file is kept as {bak.name}"
            + (" (its comments were not carried over)" if plan.lost_comments else ""))
    path.write_text(plan.text, encoding="utf-8")
    n = len(validate(plan.text).routes)
    out(f"{OK} Wrote {path} ({n} rule(s)). The daemon re-reads the file on save, so no restart.")
    return 0


def after_write_lines(ch: Choices) -> list[str]:
    lines = [f"   See where requests went:  {PACKAGE_NAME} tail",
             "   Regular expressions, input-length conditions, allow/deny lists and your own models are",
             "   edited in the file (commented examples are in place): "
             f"{DOCS_URL}/dev/api_reference/static_routing"]
    if ch.mode != "replace":
        lines += ["   Same thing in one line:", f"     {ch.one_liner()}"]
    return lines


# ── non-interactive ──


def choices_from_flags(ctx: Context, *, preset: str | None, routes: list[str], catch_all: str | None,
                       priority: str | None, declare: list[str], force: bool) -> Choices:
    ch = Choices()
    ch.presets = [p.strip() for p in (preset or "").split(",") if p.strip()]
    for p in ch.presets:
        if p not in PRESETS:
            raise WizardError(f"unknown preset {p!r} (choose from {', '.join(PRESET_ORDER)})")
    if priority is not None:
        if priority not in PRIORITY_ANSWERS:
            raise WizardError("--priority takes cost, quality, speed or balanced")
        ch.priority = priority
    for spec in routes:
        cat, _, alias = spec.partition("=")
        cat = cat.strip().upper()
        if cat not in CATEGORIES or not alias.strip():
            raise WizardError(f"--route takes CATEGORY=model (categories: {', '.join(CATEGORIES)}), "
                              f"got {spec!r}")
        if alias.strip() != DYNAMIC:
            ch.routes[cat] = alias.strip()
    for spec in declare:
        alias, _, rest = spec.partition("=")
        q, _, ctx_len = rest.partition(":")
        try:
            qv = float(q)
        except ValueError:
            raise WizardError(f"--declare takes model=quality[:context_window], got {spec!r}") from None
        if not 1 <= qv <= 10:
            raise WizardError("--declare: quality is 1 to 10")
        ch.declared[alias.strip()] = (qv, int(ctx_len) if ctx_len.strip().isdigit() else None)
    if catch_all:
        ch.aider_catch_all = catch_all.strip()
    if ctx.existing_text is not None:
        if force:
            ch.mode = "over"
        elif routes or priority is not None or declare:
            raise WizardError(f"{ctx.rules_path} is already there: add --force to write a new file (the "
                              "current one is kept as .bak), or pass only --preset to add a tool's section")
        else:
            ch.mode = "add"
            if not ch.presets:
                raise WizardError(f"{ctx.rules_path} is already there and no --preset was given: add "
                                  "--force to write a new file (the current one is kept as .bak)")
    return ch


def presets_listing() -> list[str]:
    lines = [f"{'preset':12s} {'tool':46s} measured with"]
    for name in PRESET_ORDER:
        p = PRESETS[name]
        lines.append(f"  {name:10s} {p.tool:46s} {p.version or '—'}")
    lines.append(f"what one contains: {PACKAGE_NAME} rules presets <name>")
    return lines


def preset_detail(name: str, ctx: Context) -> list[str]:
    p = PRESETS[name]
    lines = [f"{name} — {p.tool}" + (f" (measured with {p.tool} {p.version})" if p.version else ""),
             f"  {p.summary}"]
    if p.fingerprint:
        lines.append(f"  fingerprint (only this tool's requests contain it): {p.fingerprint}")
    lines.append("  the section as it would be written here:")
    ch = Choices(presets=[name])
    if name == "aider":
        c = ctx.commercial
        ch.aider_catch_all = max(c, key=lambda x: x.size).alias if c else DYNAMIC
    lines += [f"    {ln}" for ln in render_preset(name, ctx, ch)]
    return lines


__all__ = ["AIDER_ARITHMETIC_MODEL", "AIDER_ARITHMETIC_REGEX", "AIDER_TRANSLATION_MODEL",
           "AIDER_TRANSLATION_REGEX", "CATEGORIES", "Candidate", "Choices", "Context",
           "DECLARED_TEMPLATE", "DYNAMIC", "Draft", "PRESETS", "PRESET_ORDER", "Preset", "Section",
           "Wizard", "WizardError", "after_write_lines", "build", "choices_from_flags", "detect_tool",
           "is_ours", "preset_detail", "preset_in", "presets_listing", "render_file", "render_preset",
           "routes_in", "section_edited", "section_labels", "sections", "terminal_ask", "validate",
           "write"]
