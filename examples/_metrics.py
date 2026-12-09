"""Tiny client-side meter for the examples: what did the requests cost in time and compute?

speed   wall-clock seconds per request, measured here.
cost    compute proxy = model size (billion parameters, parsed from the Ollama name: "qwen3:8b" → 8,
        "gemma3:270m" → 0.27) × tokens (prompt + completion). Roughly proportional to energy / GPU time,
        and the same idea the router uses for its `cost` axis. Unit: B·tok (1 B·tok ≈ 2 GFLOP).

The daemon's own view of the same requests: `orchelio stats --since 1h`.
"""

from __future__ import annotations

import re
import time
from contextlib import contextmanager

_SIZE = re.compile(r"(\d+(?:\.\d+)?)\s*([bm])\b", re.I)


def params_b(model: str | None) -> float | None:
    m = _SIZE.search(model or "")
    if not m:
        return None
    v, unit = float(m.group(1)), m.group(2).lower()
    return v / 1000.0 if unit == "m" else v


class Meter:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    @contextmanager
    def timed(self):
        """with meter.timed() as t: ...; t["s"] is the elapsed seconds afterwards."""
        t: dict = {"s": 0.0}
        t0 = time.perf_counter()
        try:
            yield t
        finally:
            t["s"] = time.perf_counter() - t0

    def add(self, label: str, model: str | None, prompt_tokens: int | None, completion_tokens: int | None,
            seconds: float) -> None:
        pt, ct = prompt_tokens or 0, completion_tokens or 0
        size = params_b(model)
        self.rows.append({"label": label, "model": model or "?", "pt": pt, "ct": ct, "s": seconds,
                          "compute": (size * (pt + ct)) if size is not None else None})

    def report(self) -> None:
        print(f"\n{'request':<22} {'model':<20} {'in_tok':>7} {'out_tok':>7} {'sec':>8} {'B·tok':>10}")
        for r in self.rows:
            comp = f"{r['compute']:.0f}" if r["compute"] is not None else "?"
            print(f"{r['label'][:22]:<22} {r['model'][:20]:<20} {r['pt']:>7d} {r['ct']:>7d} {r['s']:>8.2f} "
                  f"{comp:>10}")
        secs = sum(r["s"] for r in self.rows)
        comps = [r["compute"] for r in self.rows if r["compute"] is not None]
        comp_s = f"{sum(comps):.0f} B·tok" if comps else "?"
        print(f"total: speed {secs:.2f} s wall, cost {comp_s} compute"
              + ("" if len(comps) == len(self.rows) else "  (streaming rows: tokens unknown, time only)"))
