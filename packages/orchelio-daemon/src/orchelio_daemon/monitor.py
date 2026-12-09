"""Live health of the local backend: what is loaded, how models are actually performing,
which ones are failing. Turns the static pool (measured speed table) into a per-moment view.

  Monitor.observe(mid, ok, ms, in_tok, out_tok)   after every call (the executor's Call rows)
  Monitor.refresh_loaded(backend)                  poll /api/ps (cheap; the service does it before routing)
  Monitor.excluded()                     mids in cool-down after consecutive failures (circuit breaker)
  Monitor.adjusted_speed(pool)           speed table with (a) observed decode/prefill rates blended in (EWMA)
                                         and (b) a reload penalty for models not loaded
  Monitor.parallel_ok(backend_env)       whether to really run cascades in parallel

Everything here only changes what the daemon *estimates*; the measured accuracy statistics are untouched.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field

from orchelio_core.pool import Pool

from .backend import Backend, BackendError

DEFAULT_COOLDOWN_S = 120.0        # exclusion time after `failure_threshold` consecutive failures
DEFAULT_FAILURE_THRESHOLD = 2
DEFAULT_EWMA_ALPHA = 0.3          # weight of the newest observation
DEFAULT_RELOAD_S = 6.0            # reload penalty when no cold-load measurement is available
LOADED_TTL_S = 3.0                # /api/ps snapshot validity
MIN_TOKENS_FOR_RATE = 8           # per-token rates from shorter prompts / answers are noise (on hardware a
                                  # 2-token "Paris" made qwen3:8b look twice as fast as calibrated)


@dataclass
class ModelHealth:
    consecutive_failures: int = 0
    excluded_until: float = 0.0
    n_ok: int = 0
    n_fail: int = 0
    ewma_sec_per_in_token: float | None = None
    ewma_sec_per_out_token: float | None = None
    last_ok_at: float | None = None
    last_error: str | None = None


@dataclass
class Monitor:
    cooldown_s: float = DEFAULT_COOLDOWN_S
    failure_threshold: int = DEFAULT_FAILURE_THRESHOLD
    alpha: float = DEFAULT_EWMA_ALPHA
    health: dict[str, ModelHealth] = field(default_factory=dict)
    loaded: set[str] = field(default_factory=set)          # aliases currently resident
    loaded_at: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ── observations ──
    def observe(self, mid: str, *, ok: bool, ms: float | None = None, prompt_tokens: int | None = None,
                completion_tokens: int | None = None, prefill_ms: float | None = None,
                decode_ms: float | None = None, error: str | None = None,
                base_rates: dict | None = None, retry_after_s: float | None = None) -> None:
        """Record one call. `base_rates` (the model's row of the speed table) seeds the EWMA so the first
        observation blends into the calibrated value instead of replacing it.

        `retry_after_s` is how long the vendor said to wait, from a rate-limit answer. A commercial
        API tells us this, and it is better information than our own cooldown: the model is not broken, it
        is busy until a stated time. So one such answer excludes the model straight away (no need to fail
        twice to learn what we were just told) for at least that long.
        """
        with self._lock:
            h = self.health.setdefault(mid, ModelHealth())
            if not ok:
                h.n_fail += 1
                h.consecutive_failures += 1
                h.last_error = error
                if retry_after_s is not None and retry_after_s > 0:
                    # the vendor's own wait, floored at our cooldown only when it is shorter than nothing
                    h.excluded_until = max(h.excluded_until, time.time() + float(retry_after_s))
                elif h.consecutive_failures >= self.failure_threshold:
                    h.excluded_until = time.time() + self.cooldown_s
                return
            h.n_ok += 1
            h.consecutive_failures = 0
            h.excluded_until = 0.0
            h.last_ok_at = time.time()
            # per-token rates: prefer the backend's split timings; else attribute the wall time to decode.
            # Too-short prompts / answers are skipped (MIN_TOKENS_FOR_RATE); the first kept observation
            # blends into the table's value when there is one.
            base = base_rates or {}
            if prompt_tokens and prompt_tokens >= MIN_TOKENS_FOR_RATE and prefill_ms:
                prev = h.ewma_sec_per_in_token
                if prev is None:
                    prev = base.get("sec_per_in_token")
                h.ewma_sec_per_in_token = self._ewma(prev, prefill_ms / 1000.0 / prompt_tokens)
            if completion_tokens and completion_tokens >= MIN_TOKENS_FOR_RATE:
                d_ms = decode_ms if decode_ms is not None else (ms if ms is not None else None)
                if d_ms:
                    prev = h.ewma_sec_per_out_token
                    if prev is None:
                        prev = base.get("sec_per_out_token")
                    h.ewma_sec_per_out_token = self._ewma(prev, d_ms / 1000.0 / completion_tokens)

    def _ewma(self, prev: float | None, x: float) -> float:
        return x if prev is None else (1 - self.alpha) * prev + self.alpha * x

    # ── circuit breaker ──
    def excluded(self) -> set[str]:
        now = time.time()
        with self._lock:
            return {m for m, h in self.health.items() if h.excluded_until > now}

    def excluded_detail(self) -> dict[str, dict]:
        """For `status` — which models are out, for how long, and why.

        "excluded after 2 failures" and "rate-limited, the vendor asked for 47 s" call for different
        actions from the user (look at the model vs wait or spread the load), so the report says which.
        """
        now = time.time()
        with self._lock:
            return {m: {"seconds_left": round(h.excluded_until - now, 1),
                        "last_error": h.last_error,
                        "failures": h.consecutive_failures}
                    for m, h in self.health.items() if h.excluded_until > now}

    def is_excluded(self, mid: str) -> bool:
        h = self.health.get(mid)
        return bool(h and h.excluded_until > time.time())

    # ── loaded models ──
    def refresh_loaded(self, backend: Backend, *, force: bool = False) -> set[str]:
        if not force and time.time() - self.loaded_at < LOADED_TTL_S:
            return self.loaded
        try:
            names = set(backend.loaded_models())
        except BackendError:
            return self.loaded
        with self._lock:
            self.loaded = names
            self.loaded_at = time.time()
        return names

    # ── adjusted estimates ──
    def adjusted_speed(self, pool: Pool, *, reload_penalty: bool = True) -> dict:
        """Copy of pool.speed_by_name (keyed by HF name) with observed rates blended in and a per-request
        reload penalty (`reload_s`) attached for models that are not currently loaded."""
        out: dict[str, dict] = {}
        for mid, meta in pool.meta_by_mid.items():
            name, alias = meta["name"], meta["alias"]
            base = dict(pool.speed_by_name.get(name) or {})
            h = self.health.get(mid)
            if h is not None:
                if h.ewma_sec_per_in_token is not None:
                    base["sec_per_in_token"] = h.ewma_sec_per_in_token
                if h.ewma_sec_per_out_token is not None:
                    base["sec_per_out_token"] = h.ewma_sec_per_out_token
            if reload_penalty and self.loaded and alias not in self.loaded:
                cold = base.get("cold_load_ms")
                base["reload_s"] = (cold / 1000.0) if cold else DEFAULT_RELOAD_S
            else:
                base["reload_s"] = 0.0
            if base:
                out[name] = base
        return out

    @staticmethod
    def parallel_ok(env: dict | None = None) -> bool:
        """Run composite members concurrently only if Ollama is configured for it (OLLAMA_NUM_PARALLEL >= 2).
        On a single GPU / CPU box concurrency just interleaves and delays the first answer."""
        env = os.environ if env is None else env
        try:
            return int(env.get("OLLAMA_NUM_PARALLEL", "1")) >= 2
        except ValueError:
            return False

    def snapshot(self) -> dict:
        now = time.time()
        return {mid: {"ok": h.n_ok, "fail": h.n_fail, "excluded_s": max(0.0, h.excluded_until - now),
                      "sec_per_out_token": h.ewma_sec_per_out_token, "last_error": h.last_error}
                for mid, h in self.health.items()}
