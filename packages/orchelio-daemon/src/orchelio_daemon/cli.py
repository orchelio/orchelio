"""Command line: a thin layer over Service.

  serve                 start the OpenAI-compatible server (uvicorn)
  status                one screen: Ollama + pool (installed vs measured, what to pull, context window,
                        calibration), classifier, cloud (key, plan, quota), rules, last 24 h by plan source.
                        Exit code 1 when something needs attention.
  login <cloud API key>     save the cloud API key (config dir) and check it against the cloud
  rules                 what routing_rules.yaml says now: its path, each route, and any mistake
  rules init            write routing_rules.yaml from a short dialogue (or from --preset / --route flags)
  rules check           what in routing_rules.yaml will not work the way it reads (never-running or
                        shadowed rules, regexes that catch a tool's own text, missing keys, ...)
  rules test "<text>"   which rule this request would take, and why the others would not (no model
                        is called, the cloud is not asked); --tool aider attaches Aider's kind of text
  rules presets [name]  the measured presets per tool, and what one would write here
  rules update <name>   replace one preset section with the current preset
  calibrate             measure this machine's speed for the installed pool models
  explain [request_id]  what the router did for one request (no id = the last one)
  tail [-n 20] [-f]     the last requests, one line each (which LLM answered, and why it was chosen)
  stats [--since 7d]    usage and the comparison against "always the biggest model"
  version

The command name comes from packaging (pyproject `[project.scripts]`) and `prog` from branding, so the
name lives in one place. All settings are environment variables `<ENV_PREFIX>NAME`
(see settings.py); the flags below override them for one invocation.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from orchelio.branding import DOCS_URL, ENV_PREFIX, PACKAGE_NAME, PRODUCT_NAME, package_version

from . import records, rules_check, rules_test, rules_wizard
from .cloud_client import CloudClient, CloudUnavailable, quota_line
from .glyphs import BAD, OK, WARN
from .records import format_stats
from .service import Service, ServiceError
from .settings import Settings


def parse_since(text: str | None) -> float | None:
    """'10m' / '24h' / '7d' / '2w' → epoch seconds; 'all' / None → None (records.parse_since, as an
    argparse type)."""
    try:
        return records.parse_since(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


def _vendor(text: str) -> str:
    """A vendor name for `providers set / rm`: the same shape as ModelRef.provider (contract §2)."""
    name = text.strip().lower()
    if not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", name):
        raise argparse.ArgumentTypeError("a vendor name is lower-case letters, digits, - and _, "
                                         "starting with a letter (e.g. openai, mistral)")
    return name


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=PACKAGE_NAME, description=f"{PRODUCT_NAME}: local LLM router for Ollama and commercial LLMs")
    p.add_argument("--config-dir", type=Path,
                   help=f"per-user files (default: {ENV_PREFIX}CONFIG_DIR or ~/.config)")
    p.add_argument("--ollama-url",
                   help=f"Ollama base URL (default: {ENV_PREFIX}OLLAMA_URL or 127.0.0.1:11434)")
    p.add_argument("--rules", type=Path, help="routing_rules.yaml (default: <config-dir>/routing_rules.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="start the server")
    s.add_argument("--host", help=f"default {ENV_PREFIX}HOST or 127.0.0.1")
    s.add_argument("--port", type=int, help=f"default {ENV_PREFIX}PORT or 8765")
    s.add_argument("--daemon-api-key",
                   help="daemon API key, required when not on loopback (tools pass it as api_key)")
    s.add_argument("--log-level", default="info")

    sub.add_parser("status", help="Ollama, pool, classifier, cloud API key and quota, rules, last 24 h")

    r = sub.add_parser("rules", help="read routing_rules.yaml and say what it means "
                                   "(where it is, what each route does, what is wrong with it)")
    r.add_argument("action", nargs="?", choices=["show", "init", "check", "test", "presets", "update"],
                   default="show",
                   help="init = write routing_rules.yaml from a short dialogue (flags below skip it); "
                        "check = what in the file will not work the way it reads; "
                        "test = which rule a request would take; "
                        "presets = the measured presets per tool; update = replace one preset section")
    r.add_argument("name", nargs="?", help="presets / update: the preset name; test: the request text")
    r.add_argument("--tool", choices=["aider"],
                   help="test: attach the kind of text this tool adds to every request")
    r.add_argument("--preset", help="init: comma-separated preset names (plain, continue, open-webui, aider)")
    r.add_argument("--route", action="append", default=[], metavar="CATEGORY=MODEL",
                   help="init: a fixed model for one category (MATH / CODE / SCIENCE / NLP / GENERAL); "
                        "repeatable; a category not given is AI Routing")
    r.add_argument("--aider-catch-all", metavar="MODEL",
                   help="init: where Aider's requests go apart from arithmetic and translation")
    r.add_argument("--priority",
                   help="init: what matters more (cost / quality / speed / balanced; sets default_priority); "
                        "test: the request's priority (a preset name, or three integers such as 8,2,0)")
    r.add_argument("--declare", action="append", default=[], metavar="MODEL=QUALITY[:CONTEXT]",
                   help="init: an installed model the tables do not know, with your quality estimate 1-10")
    r.add_argument("--yes", action="store_true", help="init / update: no questions, no confirmation")
    r.add_argument("--print", action="store_true", dest="print_only",
                   help="init: print the file instead of writing it")
    r.add_argument("--force", action="store_true",
                   help="init: write a new file over one that is there (kept as .bak); update: replace an "
                        "edited section")
    r.add_argument("--json", action="store_true")

    lg = sub.add_parser("login", help="save the cloud API key and check it")
    lg.add_argument("cloud_api_key", help="the key shown once on the web (ock_...)")

    pr = sub.add_parser("providers",
                        help="your API keys for the commercial LLM vendors (kept on this machine)")
    prs = pr.add_subparsers(dest="providers_cmd", required=True)
    prs.add_parser("list", help="which vendors have a key, and where it comes from")
    ps = prs.add_parser("set",
                        help="save a key for one vendor (asks for it; never pass it on a command line)")
    # not `choices`: a vendor declared in rules.models (contract §7) needs a key too, and its name is
    # whatever the user wrote there. The four in the table are listed in the help.
    ps.add_argument("provider", type=_vendor,
                    help=f"the vendor ({', '.join(sorted(Settings.PROVIDER_ENV))}, or one you declared "
                         "in rules.models)")
    ps.add_argument("--stdin", action="store_true", help="read the key from standard input instead of asking")
    pd = prs.add_parser("rm", help="delete the saved key for one vendor")
    pd.add_argument("provider", type=_vendor, help="the vendor")

    c = sub.add_parser("calibrate", help="measure speed on this machine")
    c.add_argument("--models",
                   help="comma-separated Ollama names to measure (default: all installed pool models)")
    c.add_argument("-n", type=int, default=3, help="prompts per task type (default 3)")

    e = sub.add_parser("explain", help="what the router did for a request (no id = the last one)")
    e.add_argument("request_id", nargs="?")
    e.add_argument("--json", action="store_true")

    st = sub.add_parser("stats", help="usage and the gain over always using the biggest model")
    st.add_argument("--since", default="7d", help="10m, 24h, 7d, 2w or all (default 7d)")
    st.add_argument("--json", action="store_true")

    tl = sub.add_parser("tail", help="the last requests, one line each: category, priority, LLM, source")
    tl.add_argument("-n", type=int, default=20, help="how many (default 20)")
    tl.add_argument("-f", "--follow", action="store_true", help="keep printing new ones (Ctrl-C to stop)")
    sub.add_parser("version", help="print the version")
    return p


def settings_from_args(args: argparse.Namespace) -> Settings:
    s = Settings.from_env()
    if args.config_dir is not None:
        s.config_dir = args.config_dir
    if args.ollama_url:
        s.ollama_url = args.ollama_url
    if args.rules is not None:
        s.rules_file = args.rules
    if getattr(args, "host", None):
        s.host = args.host
    if getattr(args, "port", None):
        s.port = args.port
    if getattr(args, "daemon_api_key", None):
        s.daemon_api_key = args.daemon_api_key
    return s


_AMBER, _GREEN, _OFF = "\033[33m", "\033[32m", "\033[0m"

# ── commands (each takes a Service so tests can inject a fake backend) ──

def _refresh_table(svc: Service) -> None:
    """The model table that `status`, `rules …` and `calibrate` read, fetched from the cloud first — the
    same one line `serve` runs at start. Reading only the cache `serve` has written would show a user
    who switched pools with ORCHELIO_CLOUD_POOL and ran the CLI alone the list from the last `serve`
    on that pool, and `rules init` would pick its defaults from it. The cloud not answering leaves
    the cache in force; `status` says which."""
    with contextlib.suppress(Exception):     # a cloud problem is reported by the command, not here
        svc.refresh_models_from_cloud()


def cmd_status(svc: Service, out: Callable[[str], None]) -> int:
    text, code = svc.status_report()
    out(highlight_attention(text) if _color_ok(out) else text)
    return code


def _color_ok(out: Callable[[str], None]) -> bool:
    """ANSI colour only when printing straight to a terminal (not piped, not redirected, not NO_COLOR)."""
    return out is print and sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def highlight_attention(text: str) -> str:
    """The `Needs attention:` block (heading + its `  - ` lines) in bold yellow; everything else untouched."""
    yellow, reset = "\033[1;33m", "\033[0m"
    lines, in_block = [], False
    for line in text.split("\n"):
        if line.startswith("Needs attention:"):
            in_block = True
        elif in_block and not line.startswith("  - "):
            in_block = False
        lines.append(f"{yellow}{line}{reset}" if in_block else line)
    return "\n".join(lines)


def cmd_login(settings: Settings, out: Callable[[str], None], *, cloud_api_key: str,
              cloud_factory: Callable[[Settings, str], CloudClient] | None = None) -> int:
    """Write the key to <config dir>/cloud_api_key (owner-only) and verify it with GET /cloud/v1/status."""
    key = cloud_api_key.strip()
    if not key.startswith("ock_"):
        out(f"{BAD} a cloud API key starts with ock_ (copy it from the web page where it was shown)")
        return 2
    path = settings.cloud_api_key_file
    if path is None:
        out(f"{BAD} no config dir to save the key in (set --config-dir or {ENV_PREFIX}CONFIG_DIR)")
        return 2
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(key + "\n")
    path.chmod(0o600)
    client = (cloud_factory or (lambda s, k: CloudClient(s.cloud_url, k, pool_name=s.cloud_pool,
                                                         timeout_s=s.cloud_timeout_s)))(settings, key)
    try:
        st = client.status()
    except CloudUnavailable as e:
        out(f"{BAD} saved to {path}, but the cloud did not accept it ({e.reason}: {e.message})")
        return 1
    finally:
        client.close()
    out(f"{OK} saved to {path}\n   {quota_line(st.get('quota'))}, "
        f"pools {', '.join(st.get('pools') or [])}")
    if settings.usage_stats:
        # said where the key is installed, because the key is what switches the statistics on
        out(f"   With a key, the daemon sends usage statistics: daily counts by kind of request and by "
            f"model, never prompts or answers. What is sent: {DOCS_URL}/legal/privacy")
    if _daemon_listening(settings):      # the daemon reads the key at start: say so, or the user waits
        out(f"{WARN} a daemon is running on {settings.host}:{settings.port} with the previous key — restart "
            f"it ({PACKAGE_NAME} serve) to use this one")
    return 0


def _mask(key: str) -> str:
    """Enough to tell two keys apart, not enough to use one. Same idea as `status`'s key[:12] + '…'."""
    k = key.strip()
    return f"{k[:6]}…{k[-4:]}" if len(k) > 12 else "…"


def cmd_providers(settings: Settings, out: Callable[[str], None], *, providers_cmd: str,
                  provider: str | None = None, stdin: bool = False,
                  ask: Callable[[str], str] | None = None,
                  declared_vendors: set[str] | None = None) -> int:
    """Your keys with the commercial vendors. They stay on this machine: the daemon calls the vendor
    with them, and the cloud is never sent one (it does not call LLMs).

    `set` never takes the key as an argument, because anything on a command line lands in the shell
    history. It asks for it without echoing, or reads one line from standard input with --stdin.
    """
    if providers_cmd == "list":
        src = settings.provider_key_sources()
        for extra in sorted(declared_vendors or ()):      # vendors that exist only in rules.models (§7)
            src.setdefault(extra, "file" if settings.provider_key(extra) else None)
        for p in sorted(src):
            where = src[p]
            if where is None:
                # a vendor that exists only in rules.models has no environment variable of its own
                envs = " / ".join(settings.PROVIDER_ENV.get(p, ()))
                how = f"{PACKAGE_NAME} providers set {p}"
                if envs:
                    how = f"{envs}, or {how}"
                out(f"   {p:10s} {'no key':14s} ({how})")
                continue
            key = settings.provider_key(p) or ""
            origin = f"environment {where}" if where != "file" else f"file {settings.provider_key_file(p)}"
            out(f"{OK} {p:10s} {_mask(key):14s} {origin}")
        return 0

    path = settings.provider_key_file(provider or "")
    if path is None:
        out(f"{BAD} no config dir to save the key in (set --config-dir or {ENV_PREFIX}CONFIG_DIR)")
        return 2

    if providers_cmd == "rm":
        if not path.exists():
            out(f"{WARN} {provider}: no key saved here, so nothing was removed")
            return 0
        path.unlink()
        out(f"{OK} {provider}: removed ({path})")
        if settings.provider_key(provider or ""):     # an export still wins, so say so
            out(f"{WARN} an environment variable is still set and wins — unset it to remove "
                "the key completely")
        return 0

    # set
    if stdin:
        key = sys.stdin.readline().strip()
    elif ask is not None:
        key = ask(f"{provider} API key (not shown): ").strip()
    else:
        import getpass
        key = getpass.getpass(f"{provider} API key (not shown): ").strip()
    if not key:
        out(f"{BAD} the key was empty; nothing saved")
        return 2
    path.parent.mkdir(parents=True, exist_ok=True)
    path.parent.chmod(0o700)
    path.write_text(key + "\n")
    path.chmod(0o600)
    out(f"{OK} {provider}: saved to {path} ({_mask(key)})")
    env_name = next((n for n in settings.PROVIDER_ENV.get(provider or "", ())
                     if os.environ.get(n, "").strip()), None)
    if env_name:      # environment wins, so a stale export would silently shadow what we just saved
        out(f"{WARN} the environment variable {env_name} is set and wins over this file")
    if _daemon_listening(settings):   # the daemon reads keys at start, like the cloud key
        out(f"{WARN} the running daemon uses the keys it read at start — restart it ({PACKAGE_NAME} serve)")
    return 0


def _daemon_listening(settings: Settings, timeout_s: float = 1.5) -> bool:
    """Is a daemon bound to the configured host:port? A TCP connect, not an HTTP round trip: while
    Ollama is generating on a CPU-only machine the daemon's /healthz can take longer than any sane
    timeout, and `login` would then skip its "restart the daemon" line."""
    import socket

    try:
        with socket.create_connection((settings.host, settings.port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _condition_text(when) -> str:
    """The `when:` of one route in the words the YAML uses, so the line can be compared to the file."""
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
        for name in ("quality", "cost", "speed"):
            rng = getattr(when.priority, name)
            if rng is not None:
                bounds = "-".join(str(b) for b in (rng.min, rng.max) if b is not None)
                parts.append(f"priority.{name}={bounds}")
    return " and ".join(parts)


def _use_text(use) -> str:
    return "AI Routing (use: dynamic)" if use == "dynamic" else str(getattr(use, "key", use))


def cmd_rules_init(svc: Service, out: Callable[[str], None], *, ask: Callable[[str], str] | None,
                   interactive: bool, preset: str | None, routes: list[str], catch_all: str | None,
                   priority: str | None, declare: list[str], yes: bool, force: bool,
                   print_only: bool) -> int:
    """`rules init`: a short dialogue — the tools in use, what matters more, one choice per category
    — writes the whole file; the same choices as flags skip the dialogue, which is what documentation,
    Docker and CI use. Presets per tool carry what was measured (rules_wizard.py). Every file written
    here ends with a commented `your-rules` section of examples.
    """
    if svc.settings.rules_path is None:
        out(f"{BAD} no config dir, so there is nowhere to keep rules "
            f"(set --config-dir or {ENV_PREFIX}CONFIG_DIR)")
        return 2
    ctx = svc.wizard_context()
    flags = bool(preset or routes or catch_all or priority or declare)
    try:
        if flags or yes:
            ch = rules_wizard.choices_from_flags(ctx, preset=preset, routes=routes, catch_all=catch_all,
                                                 priority=priority, declare=declare, force=force)
        elif not interactive or ask is None:
            out(f"{BAD} no terminal to ask on — give the choices as flags, e.g.")
            out(f"   {PACKAGE_NAME} rules init --preset open-webui,aider --priority cost "
                f"--route CODE=qwen2.5-coder:3b --aider-catch-all gpt-6.1-sol --yes")
            out(f"   ({PACKAGE_NAME} rules presets lists the presets; run this in a terminal for the "
                "dialogue)")
            return 2
        else:
            over = force and ctx.existing_text is not None
            if over:
                ctx.existing_text = None          # --force: start over without asking what to do with it
            got = rules_wizard.Wizard(ctx, ask, out).run()
            if got is None:
                out(f"{WARN} nothing written")
                return 1
            ch = got
            if over:
                ch.mode = "over"
                ctx.existing_text = svc.wizard_context().existing_text
        draft = rules_wizard.build(ctx, ch)
    except rules_wizard.WizardError as e:
        out(f"{BAD} {e}")
        return 2
    if print_only:
        out(draft.text.rstrip("\n"))
        return 0
    for line in draft.lines:
        out(line)
    out("")
    if not (yes or flags) and ask is not None:
        try:
            ans = ask("Write it? [Y/n] > ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            ans = "n"
        if ans not in ("", "y", "yes"):
            out(f"{WARN} nothing written")
            return 1
    rules_wizard.write(ctx, draft, out=out)
    for line in rules_wizard.after_write_lines(ch):
        out(line)
    return 0


def cmd_rules_check(svc: Service, out: Callable[[str], None]) -> int:
    """`rules check`: the mistakes a request would otherwise find — a rule that
    never runs or is never reached, a regex that also catches a tool's own text, a vendor without a
    key, `dynamic` without a cloud key, unusable `models` entries, constraints that leave nothing."""
    path = svc.settings.rules_path
    if path is None:
        out(f"{BAD} no config dir, so there is nowhere to keep rules "
            f"(set --config-dir or {ENV_PREFIX}CONFIG_DIR)")
        return 2
    if not path.exists():
        out(f"{WARN} no rules file at {path} — nothing to check ({PACKAGE_NAME} rules init writes one)")
        return 1
    text = path.read_text(encoding="utf-8")
    lines, code = rules_check.report(path, text, svc.check_machine())
    for ln in lines:
        out(ln)
    return code


def cmd_rules_test(svc: Service, out: Callable[[str], None], *, text: str | None, priority: str | None,
                   tool: str | None) -> int:
    """`rules test "<text>"`: the daemon's own steps on one request — classifier,
    format, tokens, the rules top-down — without calling a model or the cloud."""
    if not text:
        out(f"{BAD} give the request text: {PACKAGE_NAME} rules test \"translate this: hello\"")
        return 2
    lines, code = rules_test.explain(svc, text, priority=priority, tool=tool)
    for ln in lines:
        out(ln)
    return code


def cmd_rules_presets(svc: Service, out: Callable[[str], None], *, name: str | None) -> int:
    if name is None:
        for line in rules_wizard.presets_listing():
            out(line)
        return 0
    if name not in rules_wizard.PRESETS:
        out(f"{BAD} no preset {name!r} (choose from {', '.join(rules_wizard.PRESET_ORDER)})")
        return 2
    for line in rules_wizard.preset_detail(name, svc.wizard_context()):
        out(line)
    return 0


def cmd_rules_update(svc: Service, out: Callable[[str], None], *, name: str | None, force: bool) -> int:
    """Replace one preset section with what the preset writes today (a newer preset, or a model
    installed since). A section whose body was edited by hand is left alone unless --force."""
    if name is None or name not in rules_wizard.PRESETS:
        out(f"{BAD} which preset? (choose from {', '.join(rules_wizard.PRESET_ORDER)})")
        return 2
    ctx = svc.wizard_context()
    text = ctx.existing_text
    sec = rules_wizard.preset_in(text, name)
    if text is None or sec is None:
        out(f"{BAD} {ctx.rules_path} has no section for {name} — add one: "
            f"{PACKAGE_NAME} rules init --preset {name}")
        return 2
    if rules_wizard.section_edited(text, sec) and not force:
        out(f"{WARN} the {name} section was edited by hand since it was written, so it is left as it is "
            "(add --force to replace it anyway)")
        return 1
    ch = rules_wizard.Choices(presets=[name], mode="replace", replace=name,
                              aider_catch_all=str(sec.params.get("catch_all") or rules_wizard.DYNAMIC))
    try:
        draft = rules_wizard.build(ctx, ch)
    except rules_wizard.WizardError as e:
        out(f"{BAD} {e}")
        return 2
    if draft.text == text:
        out(f"{OK} the {name} section is already what the preset writes today — nothing changed")
        return 0
    rules_wizard.write(ctx, draft, out=out)
    return 0


def cmd_rules(svc: Service, out: Callable[[str], None], *, as_json: bool) -> int:
    """`rules`: read the file now and say what it means.

    Someone who has written a rules file needs a way to see whether the daemon has understood it.
    Three answers in one screen — where the file is, what each route does, and what is wrong with it
    — and an exit code a script can use (2 = the file is there but cannot be read, so the daemon is
    running on the last version that could).
    """
    path = svc.settings.rules_path
    if path is None:
        out(f"{BAD} no config dir, so there is nowhere to keep rules "
            f"(set --config-dir or {ENV_PREFIX}CONFIG_DIR)")
        return 2
    if not path.exists():
        if as_json:
            out(json.dumps({"path": str(path), "exists": False, "rules": None}, indent=2))
            return 0
        out(f"{WARN} no rules file at {path}")
        out(f"   write one to route by your own rules, or leave it out and {PRODUCT_NAME} decides every "
            f"request ({ENV_PREFIX}RULES=<path> keeps it elsewhere)")
        return 0
    st = path.stat()
    try:
        rules = Service._load_rules(path)
    except Exception as e:
        text = path.read_text(encoding="utf-8")
        out(f"{BAD} {path} was not read — {len(rules_check.mistakes(text, e))} mistake(s); a running daemon "
            "keeps the last version it could read, so its rules are still in force")
        for line in rules_check.explain_error(text, e):
            out(line)
        return 2
    if as_json:
        out(json.dumps({"path": str(path), "exists": True,
                        "rules": rules.model_dump(mode="json") if rules else None}, indent=2))
        return 0

    routes = list(rules.routes or []) if rules else []
    fb = getattr(rules, "fallback", "dynamic")
    fb_s = "AI Routing" if fb == "dynamic" else f"fixed ({getattr(fb, 'key', fb)})"
    dp = getattr(rules, "default_priority", None)
    dp_s = (f", default priority q={dp.quality} c={dp.cost} s={dp.speed}" if dp is not None
            else ", default priority 4/3/3 (built in)")
    out(f"Rules file: {path} ({st.st_size:,} bytes, modified "
        f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(st.st_mtime))})")
    out(f"{OK} {len(routes)} route(s), fallback {fb_s}{dp_s}")
    # a route that names a model nobody has is the mistake that is silent at run time: it never matches
    missing: list[str] = []
    try:
        installed = set(svc.installed_mids())
    except Exception:
        installed = set()
    labels = rules_wizard.section_labels(path.read_text(encoding="utf-8"))
    current: str | None = None
    for i, rule in enumerate(routes, 1):
        label = labels[i - 1] if i - 1 < len(labels) else None
        if label != current and labels and any(labels):   # headings only in a file `rules init` wrote
            current = label
            out(f"  [{label}]" if label else "  [outside any section]")
        cond = _condition_text(rule.when)
        if len(cond) > 44:                       # keep the arrow column aligned for long regexes
            cond = cond[:43] + "…"
        out(f"  {i}. {cond:<44} → {_use_text(rule.use)}")
        ref = rule.use
        if ref != "dynamic" and str(getattr(ref, "provider", "")) == "ollama":
            mid = svc.pool.mid_of_alias(ref.model)
            if installed and (mid or ref.model) not in installed and ref.model not in installed:
                missing.append(ref.model)
    declared = [m.ref.key for m in (rules.models or [])] if rules else []
    out("Declared models (rules.models): " + (", ".join(declared) or "none"))
    cons = getattr(rules, "constraints", None)
    allow = ", ".join(cons.allow) if cons is not None and cons.allow else "any"
    deny = ", ".join(cons.deny) if cons is not None and cons.deny else "none"
    out(f"Constraints: allow {allow}, deny {deny}")
    if missing:
        out(f"{WARN} not installed, so these routes never run: {', '.join(sorted(set(missing)))} "
            f"(ollama pull <model>)")
    out("   a running daemon re-reads this file when it changes, so no restart is needed; "
        f"`{PACKAGE_NAME} rules check` looks for rules that would not work the way they read")
    return 1 if missing else 0


def cmd_calibrate(svc: Service, out: Callable[[str], None], *, models: str | None, n: int) -> int:
    mids = None
    if models:
        mids = []
        for name in (x.strip() for x in models.split(",") if x.strip()):
            mid = svc.pool.mid_of_alias(name) or (name if name in svc.pool.meta_by_mid else None)
            if mid is None:
                out(f"{BAD} {name}: not a pool model (measured models: "
                    f"{', '.join(svc.pool.alias_of(m) for m in svc.pool.model_ids)})")
                return 2
            mids.append(mid)
    try:
        res = svc.calibrate(mids=mids, n=n, log=out)
    except ServiceError as e:
        out(f"{BAD} {e.message}")
        return 2
    out(f"{OK} measured {len(res['measured'])} model(s)"
        + (f", skipped {', '.join(svc.pool.alias_of(m) for m in res['skipped'])}" if res["skipped"] else "")
        + f"\n   wrote {res['latest']}")
    return 0


def cmd_tail(svc: Service, out: Callable[[str], None], *, n: int, follow: bool) -> int:
    """`tail`: the last requests as one line each, newest last; `-f` keeps printing new ones.

    For someone using a tool (Continue, Open WebUI) this is where "which LLM answered" lives when
    the daemon runs somewhere without a visible terminal.
    """
    recs = svc.store.last(n)
    for rec in recs:
        out(rec.line(svc.pool))
    if not recs:
        out(f"{WARN} no requests recorded yet")
    if not follow:
        return 0
    seen = {r.request_id for r in recs}
    try:
        while True:
            time.sleep(1.0)
            for rec in svc.store.last(50):
                if rec.request_id not in seen:
                    seen.add(rec.request_id)
                    out(rec.line(svc.pool))
    except KeyboardInterrupt:
        return 0


def cmd_explain(svc: Service, out: Callable[[str], None], *, request_id: str | None,
                as_json: bool) -> int:
    if request_id is None:                     # no id: the last request (what a tool's user wants)
        last = svc.store.last(1)
        if not last:
            out(f"{WARN} no requests recorded yet")
            return 1
        rec = last[0]
        out(f"request {rec.request_id}")
    else:
        rec = svc.record(request_id)
    if rec is None:
        out(f"{BAD} no record for {request_id}")
        return 1
    if as_json:
        from dataclasses import asdict
        out(json.dumps(asdict(rec), indent=2, ensure_ascii=False))
        return 0
    out(rec.summary(svc.pool))
    for t in rec.trace:
        out(f"  - {t}")
    return 0


def cmd_stats(svc: Service, out: Callable[[str], None], *, since: str, as_json: bool) -> int:
    try:
        since_ts = parse_since(since)
    except argparse.ArgumentTypeError as e:
        out(f"{BAD} --since {since!r}: {e}")
        return 2
    s = svc.stats(since=since_ts)
    if as_json:
        out(json.dumps(s, indent=2, ensure_ascii=False))
    else:
        out(format_stats(s, since_label=f"(last {since})" if since != "all" else "(all time)"))
    return 0




def cmd_serve(settings: Settings, *, log_level: str) -> int:
    import uvicorn

    from .app import create_app

    if not settings.is_loopback and not settings.daemon_api_key:
        print(f"{BAD} refusing to listen on {settings.host} without a daemon API key (--daemon-api-key or "
              f"{ENV_PREFIX}DAEMON_API_KEY; tools then pass it as api_key)",
              file=sys.stderr)
        return 2
    svc = Service(settings)

    def note(message: str) -> None:
        """A line the service wants on this terminal: the first request that bypassed the routing, a
        reload of the rules file, a rules file that could not be read. The message brings its own
        glyph, so the colour follows from it; a redirected output keeps the text and loses the colour."""
        colour = _GREEN if message.startswith(OK) else _AMBER
        print(f"{colour}{message}{_OFF}" if sys.stderr.isatty() else message, file=sys.stderr)

    svc.notice = note
    # one line per request, so a tool's user can see which LLM answered. Off with
    # ORCHELIO_REQUEST_LOG=off; uvicorn's own access lines are suppressed when it is on, because
    # they say the same thing with less in them.
    if settings.request_log:
        svc.on_request = lambda rec: print(rec.line(svc.pool), file=sys.stderr, flush=True)
    svc.refresh_models_from_cloud()      # the table's model list, cached in the config dir
    svc.refresh_cloud_state()            # §11.5: version, monitor number, lease
    svc.start_cloud_poll()               # ... and again every cloud_poll_s while serving
    svc.start_usage_reporter()           # §11.8: cached uses are reported every minute
    svc.start_stats_reporter()           # §11.10: usage statistics (sums by day), unless switched off
    newer = svc.newer_version()
    if newer:
        note(svc.newer_version_line(newer))
    if svc.models_refresh_note:
        print(svc.models_refresh_note, file=sys.stderr)
    if not settings.effective_cloud_api_key:
        # A daemon started without the key must say so, or the user cannot tell that no model
        # selection is happening. `status` and `explain` say it too; the start is where the key-less
        # user is looking.
        note(f"{WARN} no {PRODUCT_NAME} Cloud API Key: no model selection — every request goes to your "
             f"rules, then the cheapest installed model. Get a key at {DOCS_URL}/dev/keys and run "
             f"{PACKAGE_NAME} login <key>, then restart")
    if svc.rules_error:        # a typo in routing_rules.yaml: the daemon serves, but not by your rules
        note(f"{WARN} {svc.rules_error} — your rules are not in force ({PACKAGE_NAME} rules says where "
             "the mistake is); save a corrected file and it is picked up without a restart")
    warning = svc.classifier_warning          # say it before the server banner, where it is still visible
    if warning:
        print(warning, file=sys.stderr)
    secs = svc.warmup()          # the classifier loads now, not on the first user request
    if secs:
        print(f"{OK} classifier ready ({secs:.1f} s)", file=sys.stderr)
    if settings.calibrate_on_start:
        # measure this machine's speed in the background, smallest model first,
        # while no request is being served; the daemon serves from the first second regardless
        n = svc.start_background_calibration(log=lambda m: print(f"speed: {m}", file=sys.stderr))
        if n:
            print(f"measuring the speed of {n} local model(s) in the background (idle only)",
                  file=sys.stderr)
    uvicorn.run(create_app(settings, service=svc), host=settings.host, port=settings.port,
                log_level=log_level, access_log=not settings.request_log)
    return 0


def main(argv: Sequence[str] | None = None, *, service_factory: Callable[[Settings], Service] | None = None,
         out: Callable[[str], None] = print, cloud_factory=None,
         ask: Callable[[str], str] | None = None, interactive: bool | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "version":
        out(f"{PRODUCT_NAME} {package_version()}")
        return 0
    settings = settings_from_args(args)
    if args.cmd == "serve":
        return cmd_serve(settings, log_level=args.log_level)
    if args.cmd == "login":
        return cmd_login(settings, out, cloud_api_key=args.cloud_api_key, cloud_factory=cloud_factory)
    if args.cmd == "providers":   # no Service: reading or writing a key must work with no Ollama running
        vendors: set[str] = set()
        with contextlib.suppress(Exception):   # a broken rules file must not stop a key being saved
            rules = Service._load_rules(settings.effective_rules_file)
            vendors = {str(m.ref.provider) for m in (rules.models if rules else [])
                       if str(m.ref.provider) != "ollama"}
        return cmd_providers(settings, out, providers_cmd=args.providers_cmd,
                             provider=getattr(args, "provider", None),
                             stdin=getattr(args, "stdin", False), declared_vendors=vendors)
    svc = (service_factory or Service)(settings)
    if args.cmd in ("status", "rules", "calibrate"):
        _refresh_table(svc)
    if args.cmd == "status":
        return cmd_status(svc, out)
    if args.cmd == "rules":
        if args.action == "init":
            tty = interactive if interactive is not None else (sys.stdin.isatty() and sys.stdout.isatty())
            return cmd_rules_init(svc, out, ask=ask or (rules_wizard.terminal_ask if tty else None),
                                  interactive=tty,
                                  preset=args.preset, routes=args.route, catch_all=args.aider_catch_all,
                                  priority=args.priority, declare=args.declare, yes=args.yes,
                                  force=args.force, print_only=args.print_only)
        if args.action == "check":
            return cmd_rules_check(svc, out)
        if args.action == "test":
            return cmd_rules_test(svc, out, text=args.name, priority=args.priority, tool=args.tool)
        if args.action == "presets":
            return cmd_rules_presets(svc, out, name=args.name)
        if args.action == "update":
            return cmd_rules_update(svc, out, name=args.name, force=args.force)
        return cmd_rules(svc, out, as_json=args.json)
    if args.cmd == "calibrate":
        return cmd_calibrate(svc, out, models=args.models, n=args.n)
    if args.cmd == "tail":
        return cmd_tail(svc, out, n=args.n, follow=args.follow)
    if args.cmd == "explain":
        return cmd_explain(svc, out, request_id=args.request_id, as_json=args.json)
    if args.cmd == "stats":
        return cmd_stats(svc, out, since=args.since, as_json=args.json)
    return 2


if __name__ == "__main__":
    sys.exit(main())
