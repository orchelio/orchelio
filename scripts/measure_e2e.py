#!/usr/bin/env python3
"""Apples-to-apples: the same prompt, the same conditions, "direct" next to "through Orchelio".

Measures what a user feels — Enter → first visible character, and the display speed after it — with
everything inside the clock (network, queue, model load, thinking, the daemon's classification and
selection, the cloud round trip). Nothing is subtracted or excluded.

    uv run python scripts/measure_e2e.py qwen3:8b qwen3:1.7b orchelio:quality orchelio:frugal
    uv run python scripts/measure_e2e.py claude-haiku-5-5 gpt-6.1-sol orchelio:quality --runs 5
    uv run python scripts/measure_e2e.py qwen3:8b --no-warmup          # the first run is a cold load

For a plain model name both sides are measured: "direct" calls Ollama (or the vendor) exactly the way
the daemon would, with the same decoding (temperature 0, thinking off, the daemon's num_ctx; a
commercial model's measured effort), and "orchelio" sends the same request to the running daemon
with that model as a pass-through. For `orchelio` / `orchelio:<preset>` only the daemon side exists,
and the table says which model answered. Each target gets one untimed warm-up first (so a cold model
load does not dominate a 3-run median) unless --no-warmup.

Needs: the daemon running (default http://127.0.0.1:8765); Ollama for local models; provider keys
(`orchelio providers set <vendor>`) for commercial ones — the direct call uses the same keys and the
same request code as the daemon (`orchelio_daemon.commercial`). The vendor calls cost money: a run is
in the order of $0.001 per commercial model.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import httpx

from orchelio_core.pool import model_meta_from_list
from orchelio_daemon.backend import OllamaBackend
from orchelio_daemon.commercial import backends_for_pool
from orchelio_daemon.executor import GEN_OPTIONS
from orchelio_daemon.probe import ProbeResult, median, probe_backend, probe_openai_sse
from orchelio_daemon.settings import Settings

DEFAULT_PROMPT = "List ten everyday objects, one per line, and add a short reason each one is useful."


def _load_meta(settings: Settings) -> dict:
    with open(settings.models_json) as f:
        return model_meta_from_list(json.load(f).get("models", []))


def _direct_backend(alias: str, meta_by_mid: dict, settings: Settings, timeout_s: float,
                    decoding: str = "routed"):
    """The backend that would serve `alias` when called directly, and the options to send.

    `decoding` picks which side of the daemon the direct call mirrors. "routed" = what AI Routing sends
    (the measured decoding: temperature 0, thinking off), the fair control for an `orchelio:*` row.
    "ollama" = Ollama's own defaults plus num_ctx, which is what a pass-through request sends (contract
    §3: naming a model behaves as if you had called Ollama) — qwen3 then thinks, and on a CPU the first
    visible character arrives tens of seconds later. Measuring "routed" against pass-through rows
    compares two different conditions; this flag makes the pairing explicit.
    """
    meta = next((m for m in meta_by_mid.values() if m.get("alias") == alias), None)
    provider = (meta or {}).get("provider") or "ollama"
    if provider == "ollama":
        opts = dict(GEN_OPTIONS) if decoding == "routed" else {}
        if settings.num_ctx:
            opts["num_ctx"] = int(settings.num_ctx)
        return OllamaBackend(settings.ollama_url), opts, "ollama"
    vendors = backends_for_pool(meta_by_mid, settings.provider_key, timeout_s=timeout_s)
    if provider not in vendors:
        raise SystemExit(f"{alias}: no backend for provider {provider!r}")
    return vendors[provider], {}, provider


def _fmt_ms(x: float | None) -> str:
    return "-" if x is None else f"{x:8.0f}"


def _fmt_rate(x: float | None) -> str:
    return "-" if x is None else f"{x:7.1f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="+",
                    help="model aliases (qwen3:8b, claude-haiku-5-5) and/or orchelio[:preset]")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--no-warmup", action="store_true", help="skip the untimed first call per target")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--daemon", default=None,
                    help="daemon base URL (default: from settings, http://127.0.0.1:8765)")
    ap.add_argument("--daemon-api-key", default=None)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--out", default=None, help="write every run as a CSV row here")
    ap.add_argument("--direct-decoding", choices=["routed", "ollama"], default="routed",
                    help="direct local calls: 'routed' = the decoding AI Routing uses (thinking off); "
                         "'ollama' = Ollama's own defaults, which is what a pass-through request sends")
    ap.add_argument("--direct-only", action="store_true")
    ap.add_argument("--orchelio-only", action="store_true")
    args = ap.parse_args(argv)

    settings = Settings.from_env()
    meta_by_mid = _load_meta(settings)
    daemon_url = (args.daemon or f"http://{settings.host}:{settings.port}").rstrip("/") + "/v1"
    messages = [{"role": "user", "content": args.prompt}]
    client = httpx.Client(timeout=httpx.Timeout(connect=10.0, read=args.timeout, write=30.0, pool=10.0))

    rows: list[dict] = []          # every run, for --out
    summary: list[tuple] = []      # (target, mode, answered_by, n, first, cps, total, out_tok)

    def run_many(label: str, mode: str, fn) -> None:
        results: list[ProbeResult] = []
        if not args.no_warmup:
            fn()
        for _ in range(args.runs):
            r = fn()
            results.append(r)
            stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
            rows.append({"target": label, "mode": mode, **r.to_dict(), "ts": stamp})
            if not r.ok:
                print(f"  {label} [{mode}] failed: {r.error}", file=sys.stderr)
        ok = [r for r in results if r.ok]
        answered = sorted({r.answered_by for r in ok if r.answered_by})
        toks = [float(r.completion_tokens) for r in ok if r.completion_tokens is not None]
        summary.append((label, mode, ",".join(answered) or "-", len(ok),
                        median([r.first_char_ms for r in ok]), median([r.display_cps for r in ok]),
                        median([r.total_ms for r in ok]), median(toks)))

    def direct(be, opts, target):
        return lambda: probe_backend(be, target, messages, options=opts)

    def through(target):
        return lambda: probe_openai_sse(client, daemon_url, target, messages, api_key=args.daemon_api_key)

    for target in args.targets:
        routed = target == "orchelio" or target.startswith("orchelio:")
        if not routed and not args.orchelio_only:
            be, opts, provider = _direct_backend(target, meta_by_mid, settings, args.timeout,
                                                 decoding=args.direct_decoding)
            tag = f"direct/{provider}" + (f" ({args.direct_decoding})" if provider == "ollama" else "")
            run_many(target, tag, direct(be, opts, target))
        if not args.direct_only:
            run_many(target, "orchelio", through(target))

    print()
    head = f"{'target':20s} {'mode':16s} {'answered by':20s} {'n':>2s} {'first char ms':>13s} "
    head += f"{'display cps':>11s} {'total ms':>9s} {'out tok':>7s}"
    print(head)
    for label, mode, answered, n, first, cps, total, tok in summary:
        line = f"{label:20s} {mode:16s} {answered:20s} {n:2d} {_fmt_ms(first):>13s} {_fmt_rate(cps):>11s} "
        line += f"{_fmt_ms(total):>9s} {'-' if tok is None else f'{tok:7.0f}':>7s}"
        print(line)
    print("\nfirst char = Enter → first visible character (everything included); "
          "display cps = visible chars/s after that; medians over n runs; "
          "out tok = billed output tokens (thinking included where counted)")

    if args.out:
        path = Path(args.out)
        new = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} rows to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
