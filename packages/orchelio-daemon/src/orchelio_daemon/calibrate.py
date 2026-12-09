"""Speed calibration on the user's machine.

Accuracy is a property of the model (measured DB, shipped). Speed is a property of the machine, so it
is measured here: for each installed pool model, 4 task types × N prompts, warm (after a throw-away
warm-up with an unrelated prompt so Ollama's prompt cache does not flatter the first request), tasks
interleaved round-robin (system prompts change between consecutive requests, like real traffic), one
request at a time. Records what Ollama reports (prompt_eval / eval counts and durations, load_duration)
and writes:
  speed_latest.csv              per model: latency_ms (warm TTFT p50), chars_per_sec, sec_per_in/out_token,
                                cold_load_ms, … — replaces the shipped table for routing
  speed_by_task_calibrated.csv  per model × task: rates and out_tokens_p50 — information only. The expected
                                completion length the daemon uses stays the shipped speed_by_task_latest.csv:
                                verbosity is a property of the model on real task data (300+ questions),
                                not of the machine, and 3 canned prompts distort it.
Rows for models not measured this time are kept (merge).
"""

from __future__ import annotations

import csv
import statistics
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from orchelio_core.pool import Pool
from orchelio_core.prompts import (
    SYSTEM_PROMPT_CLS_MRPC,
    SYSTEM_PROMPT_CODE,
    SYSTEM_PROMPT_GEN_MATH,
    code_prompt,
    mc_prompt,
    plain_prompt,
)

from .backend import Backend, BackendError

NUM_PREDICT = {"mc": 256, "cls": 256, "gen": 1024, "code": 2048}
WARMUP_PROMPT = "Reply with the single word OK."
WARMUP_NUM_PREDICT = 8
TASKS = ("mc", "cls", "gen", "code")

# Representative prompts per task type, shaped like the prompts behind the statistics (same system
# prompts, same layout).
_MC = [
    ("Which planet is the largest in the Solar System?", ["Mars", "Jupiter", "Venus", "Earth"]),
    ("What is the chemical symbol for gold?", ["Ag", "Au", "Gd", "Go"]),
    ("Which of these is a prime number?", ["21", "27", "29", "33"]),
    ("Who wrote 'Pride and Prejudice'?", ["Charlotte Brontë", "Jane Austen", "Mary Shelley", "George Eliot"]),
    ("The process by which plants make food using sunlight is called", ["respiration", "photosynthesis",
                                                                        "fermentation", "transpiration"]),
]
_CLS = [
    ("The cat sat on the mat.", "A cat was sitting on the mat."),
    ("Shares rose 3% after the earnings report.", "The company announced a new CEO."),
    ("He arrived late because of traffic.", "Traffic made him arrive late."),
    ("The museum opens at nine.", "The library closes at five."),
    ("She adopted two dogs last year.", "Two dogs were adopted by her last year."),
]
_GEN = [
    "A train travels 60 km in 45 minutes. What is its speed in km/h?",
    "Tom has 3 boxes with 12 apples each. He gives away 10 apples. How many apples does he have left?",
    "A shirt costs $40 and is on sale for 25% off. What is the sale price in dollars?",
    "If 5 workers build a wall in 8 days, how many days would 10 workers take at the same rate?",
    "Lily reads 15 pages a day. How many pages does she read in 2 weeks?",
]
_CODE = [
    ('def is_prime(n: int) -> bool:\n    """Return True if n is a prime number."""\n', None),
    ('def reverse_words(s: str) -> str:\n    """Reverse the order of words in s."""\n', None),
    ("Write a function to find the shared elements from the given two lists.",
     "assert set(similar_elements((3, 4, 5, 6),(5, 7, 4, 10))) == set((4, 5))"),
    ('def fib(n: int) -> int:\n    """Return the n-th Fibonacci number (fib(0) == 0)."""\n', None),
    ("Write a python function to check whether a number is a perfect square.",
     "assert is_perfect_square(16) == True"),
]


def build_prompts(task: str, n: int) -> list[str]:
    if task == "mc":
        return [mc_prompt(q, c) for q, c in _MC[:n]]
    if task == "cls":
        return [plain_prompt(f"sentence1: {a}\nsentence2: {b}", SYSTEM_PROMPT_CLS_MRPC) for a, b in _CLS[:n]]
    if task == "gen":
        return [plain_prompt(q, SYSTEM_PROMPT_GEN_MATH) for q in _GEN[:n]]
    if task == "code":
        return [code_prompt(stem, test, SYSTEM_PROMPT_CODE) for stem, test in _CODE[:n]]
    raise ValueError(task)


def _timed_call(backend: Backend, alias: str, prompt: str, num_predict: int) -> dict:
    """One streamed request; TTFT from the client clock, the rest from Ollama's reported durations."""
    t0 = time.perf_counter()
    ttft = None
    out_chars = 0
    final: dict = {}
    for ch in backend.chat_stream(alias, [{"role": "user", "content": prompt}],
                                  options={"temperature": 0.0, "num_predict": num_predict}):
        if ttft is None and (ch.text or not ch.done):
            ttft = time.perf_counter() - t0        # first generated token, even if its text is empty
        if ch.text:
            out_chars += len(ch.text)
        if ch.done:
            final = ch.raw or {}
            break
    wall = time.perf_counter() - t0
    ns = 1e6
    return {
        "ttft_ms": round(ttft * 1000, 1) if ttft is not None else None,
        "wall_ms": round(wall * 1000, 1),
        "out_chars": out_chars,
        "load_ms": round(final.get("load_duration", 0) / ns, 1),
        "prompt_eval_count": final.get("prompt_eval_count"),
        "prompt_eval_ms": round(final.get("prompt_eval_duration", 0) / ns, 1),
        "eval_count": final.get("eval_count"),
        "eval_ms": round(final.get("eval_duration", 0) / ns, 1),
        "done_reason": final.get("done_reason"),
    }


def _rate(count, ms):
    return round(count / (ms / 1000.0), 1) if count and ms and ms > 0 else None


def _median(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.median(vals), 1) if vals else None


def _p90(vals):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    return round(vals[max(0, int(round(0.9 * (len(vals) - 1))))], 1)


def measure_model(backend: Backend, name: str, alias: str, *, n: int = 3, tasks=TASKS,
                  log: Callable[[str], None] | None = None) -> tuple[dict, list[dict]] | None:
    """Warm-up + round-robin requests for one model → (latest_row, by_task_rows); None if warm-up fails."""
    log = log or (lambda s: None)
    try:
        wu = _timed_call(backend, alias, WARMUP_PROMPT, WARMUP_NUM_PREDICT)
    except BackendError as e:
        log(f"[{alias}] warm-up failed: {e}")
        return None
    cold_load_ms = wu["load_ms"]
    log(f"[{alias}] warm-up load={cold_load_ms}ms ttft={wu['ttft_ms']}ms")
    prompts = {t: build_prompts(t, n) for t in tasks}
    schedule = [(t, p) for i in range(n) for t in tasks if i < len(prompts[t]) for p in [prompts[t][i]]]
    rows = []
    for t, prompt in schedule:
        try:
            r = _timed_call(backend, alias, prompt, NUM_PREDICT[t])
        except BackendError as e:
            log(f"[{alias}/{t}] failed: {e}")
            continue
        r["task"] = t
        rows.append(r)
        log(f"[{alias}/{t}] ttft={r['ttft_ms']}ms wall={r['wall_ms']}ms in={r['prompt_eval_count']} "
            f"out={r['eval_count']} [{r['done_reason']}]")
    if not rows:
        return None
    stamp = datetime.now().strftime("%Y/%m/%d %H:%M:%S")
    by_task = []
    for t in tasks:
        tr = [r for r in rows if r["task"] == t]
        if not tr:
            continue
        by_task.append({
            "datetime": stamp, "model": name, "alias": alias, "task": t, "n": len(tr),
            "ttft_ms_p50": _median([r["ttft_ms"] for r in tr]),
            "wall_ms_p50": _median([r["wall_ms"] for r in tr]),
            "in_tokens_p50": _median([r["prompt_eval_count"] for r in tr]),
            "out_tokens_p50": _median([r["eval_count"] for r in tr]),
            "prefill_tps_p50": _median([_rate(r["prompt_eval_count"], r["prompt_eval_ms"]) for r in tr]),
            "decode_tps_p50": _median([_rate(r["eval_count"], r["eval_ms"]) for r in tr]),
            "n_truncated": sum(1 for r in tr if r["done_reason"] == "length"),
        })
    in_tok = sum((r["prompt_eval_count"] or 0) for r in rows)
    in_ms = sum((r["prompt_eval_ms"] or 0) for r in rows)
    out_tok = sum((r["eval_count"] or 0) for r in rows)
    out_ms = sum((r["eval_ms"] or 0) for r in rows)
    out_chars = sum(r["out_chars"] for r in rows)
    latest = {
        "datetime": stamp, "model": name, "alias": alias,
        "latency_ms": _median([r["ttft_ms"] for r in rows]),
        "chars_per_sec": _rate(out_chars, out_ms),
        "ttft_ms_p50": _median([r["ttft_ms"] for r in rows]),
        "ttft_ms_p90": _p90([r["ttft_ms"] for r in rows]),
        "decode_tps": _rate(out_tok, out_ms),
        "prefill_tps": _rate(in_tok, in_ms),
        "sec_per_in_token": round(in_ms / 1000.0 / in_tok, 6) if in_tok else None,
        "sec_per_out_token": round(out_ms / 1000.0 / out_tok, 6) if out_tok else None,
        "chars_per_out_token": round(out_chars / out_tok, 3) if out_tok else None,
        "cold_load_ms": cold_load_ms,
        # The median prompt length behind `ttft_ms_p50` above. A streamed request's
        # speed axis is `ttft + k·(total − ttft)` (orchelio_core.utility.felt_time_sec), and reading the
        # prompt is part of that wait, so the selection prices the difference between this length and the
        # request's own at `sec_per_in_token`.
        "ttft_in_tokens": _median([r["prompt_eval_count"] for r in rows]),
        "n_requests": len(rows),
        "n_truncated": sum(1 for r in rows if r["done_reason"] == "length"),
    }
    return latest, by_task


LATEST_FIELDS = ["datetime", "model", "alias", "latency_ms", "chars_per_sec", "ttft_ms_p50", "ttft_ms_p90",
                 "decode_tps", "prefill_tps", "sec_per_in_token", "sec_per_out_token", "chars_per_out_token",
                 "cold_load_ms", "n_requests", "n_truncated",
                 "overhead_ms",      # kept so a rewrite does not drop the commercial rows' c
                 "ttft_in_tokens"]   # the prompt length behind ttft_ms_p50
BY_TASK_FIELDS = ["datetime", "model", "alias", "task", "n", "ttft_ms_p50", "wall_ms_p50", "in_tokens_p50",
                  "out_tokens_p50", "prefill_tps_p50", "decode_tps_p50", "n_truncated"]


def merge_csv(path: Path, new_rows: list[dict], key_fields: list[str], fieldnames: list[str]) -> None:
    """Replace rows whose key matches a measured row; keep the others."""
    measured = {tuple(r[k] for k in key_fields) for r in new_rows}
    old: list[dict] = []
    if path.exists():
        with path.open(newline="") as f:
            old = [r for r in csv.DictReader(f) if tuple(r.get(k) for k in key_fields) not in measured]
    rows = old + [{k: ("" if v is None else v) for k, v in r.items()} for r in new_rows]
    rows.sort(key=lambda r: tuple(str(r.get(k, "")) for k in key_fields))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def calibrate(pool: Pool, backend: Backend, out_dir: Path, *, mids: list[str] | None = None, n: int = 3,
              log: Callable[[str], None] | None = None) -> dict:
    """Measure the installed pool models (or `mids`) and update the speed CSVs in `out_dir`.
    Returns {"measured": [mids], "skipped": [mids], "latest": path, "by_task": path}."""
    log = log or (lambda s: None)
    installed = set(backend.list_models())
    targets = [m for m in (mids or pool.model_ids) if pool.alias_of(m) in installed]
    latest_rows, by_task_rows, measured, skipped = [], [], [], []
    for mid in targets:
        res = measure_model(backend, pool.name_of(mid), pool.alias_of(mid), n=n, log=log)
        if res is None:
            skipped.append(mid)
            continue
        latest, by_task = res
        latest_rows.append(latest)
        by_task_rows.extend(by_task)
        measured.append(mid)
    latest_path, by_task_path = out_dir / "speed_latest.csv", out_dir / "speed_by_task_calibrated.csv"
    if latest_rows:
        merge_csv(latest_path, latest_rows, ["model"], LATEST_FIELDS)
        merge_csv(by_task_path, by_task_rows, ["model", "task"], BY_TASK_FIELDS)
    return {"measured": measured, "skipped": skipped, "latest": latest_path, "by_task": by_task_path}
