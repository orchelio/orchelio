"""Speed of the local models, measured on this machine.

The shipped speed table was measured on a reference machine. Routing with another machine's numbers is
wrong in both directions (a GPU machine is many times faster, an old laptop slower), so the shipped
numbers are never used as they are. What happens instead:

  1. The daemon starts and serves at once; measuring runs in the background, only while no request has
     been seen for `idle_s` seconds, one model at a time.
  2. The first model measured is the *reference*: always the smallest routing candidate (fastest to
     load, so the daemon has a machine-specific number within seconds).
  3. Until a model has its own measurement, its speed is the shipped row *scaled* by the reference's
     ratio — measured / shipped — separately for input processing and generation, because the two
     scale differently between machines. The shipped table is used as a *shape* (model A is this many
     times slower than model B), never as absolute values. Load time is not scaled (it is disk and
     memory, not compute) and keeps the shipped value until a cold load is observed. A model declared in
     rules.models has no shipped row; its shape is its parameter count relative to the reference.
  4. Each measured model replaces its estimate; the row is written to <config>/speed_latest.csv
     (the file `calibrate` writes) and the pool reloads it. `explain` and `status` say which
     models are measured and which are still estimates from the reference.
  5. Afterwards the Monitor keeps blending real traffic in. Re-measuring is triggered by
     the `calibrate` command, by a model that appears in the pool, or by an Ollama version change.

One measurement is one streamed request on the path the daemon itself uses for routed traffic
(`/api/chat`, the routed decoding: temperature 0, thinking off, the daemon's num_ctx), with a fixed
prompt that yields about a hundred tokens so the generation rate is stable. The wall clock gives the
first visible character and the display rate (`probe.py`); Ollama's own counters on the final chunk
give the per-token rates the estimate formula needs and the load time. A model that was not resident
is measured twice: the first call records the cold load, the second the warm numbers.

Only routing candidates are measured — pool models that are installed, plus declared ones. A model
that is only ever named directly (pass-through) is not routed by speed, so it is not measured.
"""

from __future__ import annotations

import contextlib
import csv
import json
import logging
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from orchelio.branding import PACKAGE_NAME
from orchelio_core.pool import Pool, load_speed_table

from .backend import Backend, BackendError
from .calibrate import LATEST_FIELDS, merge_csv
from .probe import ProbeResult, probe_backend

logger = logging.getLogger(__name__)

# Enough for a stable generation rate (a 2-token "Paris" is noise), short enough to cost a few seconds
# on a CPU. Not a task-type prompt on purpose: the expected answer length per task comes from the
# shipped by-task table, which is a property of the model, not of the machine (calibrate.py docstring).
# The preamble brings the input to ~150 tokens, the size of a real request (system prompt + question):
# prompt processing has a fixed cost per request, and a 30-token probe spreads it over so few tokens
# that the per-token input rate comes out 1.65x the table's. Measured at a realistic
# length, the rate is the one the estimate formula will multiply real inputs by.
PROBE_PREAMBLE = (
    "You are a helpful assistant answering a short everyday question. Keep the answer plain and brief: "
    "no headings, no preface, no closing remarks. Use one line per item and keep each line under "
    "fifteen words. Do not number the lines with anything but a digit and a period. If an item is "
    "ambiguous, pick the most common meaning and move on. Answer in English.\n\n"
)
PROBE_PROMPT = (PROBE_PREAMBLE
                + "List ten everyday objects, one per line, and add a short reason each one is useful.")
PROBE_NUM_PREDICT = 160
ROUTED_DECODING = {"temperature": 0.0, "think": False}
DEFAULT_IDLE_S = 10.0
STATE_FILE = "speed_calibration.json"
# Ollama reports a few ms of load_duration even for a resident model; a real load is hundreds of ms
# (1-6 s on a CPU). Below this the model was resident and the call is the warm measurement already.
COLD_LOAD_MIN_MS = 200.0

SOURCE_MEASURED = "measured"      # this machine, this daemon's own run or an earlier calibrate
SOURCE_SCALED = "scaled"          # shipped shape × the reference's ratio
SOURCE_PARAMS = "params"          # declared model: reference × parameter-count ratio
SOURCE_NONE = "none"              # nothing to go on (no reference yet, no shipped row)


def parse_params(size: str | None) -> float | None:
    """'4.0B' → 4.0e9, '270M' → 2.7e8 (Ollama's details.parameter_size)."""
    if not size:
        return None
    m = re.match(r"^\s*([0-9.]+)\s*([KMBT])\b", size.strip(), re.I)
    if not m:
        return None
    n, unit = float(m.group(1)), m.group(2).upper()
    return n * {"K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}[unit]


@dataclass
class Measurement:
    """One model's measured row (LATEST_FIELDS) plus the wall-clock numbers that are not in the table."""
    row: dict
    first_char_ms: float | None
    display_cps: float | None
    cold_load_ms: float | None


def _row_from_probe(name: str, alias: str, warm: ProbeResult, counters: dict,
                    cold_load_ms: float | None) -> Measurement:
    """`counters` are Ollama's fields off the final chunk (prompt_eval_duration, eval_duration,
    done_reason). Without them (a backend that reports no split timings) the wall clock stands in: the
    first visible character bounds the prompt side, the display phase the generation side."""
    ns = 1e6
    in_tok = warm.prompt_tokens
    out_tok = warm.completion_tokens
    prefill_ms = (counters.get("prompt_eval_duration") or 0) / ns or None
    decode_ms = (counters.get("eval_duration") or 0) / ns or None
    if prefill_ms is None and warm.first_char_ms is not None:
        prefill_ms = warm.first_char_ms
    if decode_ms is None and warm.first_char_ms is not None and warm.total_ms is not None:
        decode_ms = max(warm.total_ms - warm.first_char_ms, 0.0) or None
    stamp = datetime.now().strftime("%Y/%m/%d %H:%M:%S")
    sec_in = (prefill_ms / 1000.0 / in_tok) if (prefill_ms and in_tok) else None
    sec_out = (decode_ms / 1000.0 / out_tok) if (decode_ms and out_tok) else None
    row = {
        "datetime": stamp, "model": name, "alias": alias,
        "latency_ms": round(warm.first_char_ms, 1) if warm.first_char_ms is not None else None,
        "chars_per_sec": round(warm.display_cps, 1) if warm.display_cps is not None else None,
        "ttft_ms_p50": round(warm.first_char_ms, 1) if warm.first_char_ms is not None else None,
        "ttft_ms_p90": None,
        "decode_tps": round(out_tok / (decode_ms / 1000.0), 1) if (decode_ms and out_tok) else None,
        "prefill_tps": round(in_tok / (prefill_ms / 1000.0), 1) if (prefill_ms and in_tok) else None,
        "sec_per_in_token": round(sec_in, 6) if sec_in else None,
        "sec_per_out_token": round(sec_out, 6) if sec_out else None,
        "chars_per_out_token": round(warm.visible_chars / out_tok, 3) if out_tok else None,
        "cold_load_ms": round(cold_load_ms, 1) if cold_load_ms is not None else None,
        # How long the probe's prompt was, so that the time to the first character
        # above (`ttft_ms_p50`) can be priced for a request of another length (orchelio_core.utility
        # .ttft_sec). A streamed request's speed axis is `ttft + k·(total − ttft)`, so the selection
        # needs the time, not a share of this one probe's total. The cold load is not in it: this is the
        # warm probe, and the daemon's monitor adds `reload_s` separately.
        "ttft_in_tokens": in_tok or None,
        "n_requests": 1,
        "n_truncated": 1 if counters.get("done_reason") == "length" else 0,
    }
    return Measurement(row=row, first_char_ms=warm.first_char_ms, display_cps=warm.display_cps,
                       cold_load_ms=cold_load_ms)


def _probe_with_counters(backend: Backend, alias: str, options: dict) -> tuple[ProbeResult, dict]:
    """probe_backend, plus Ollama's own counters read off the final chunk.

    The prompt carries a fresh nonce every time. Ollama caches the processed prompt prefix, so a
    repeated prompt (the warm call after a cold one, or a re-measurement) would have its input side
    served from the cache and its per-token prompt rate come out 2-4x too fast (input rates 0.2-0.8x
    of the table's, while generation rates match it within a few percent). The output side is
    unaffected either way."""
    nonce = f"[probe {uuid.uuid4().hex[:12]}] "
    msgs = [{"role": "user", "content": nonce + PROBE_PROMPT}]
    counters: dict = {}

    class _Spy:
        """Wraps the backend so the final chunk's raw body can be kept after the probe has consumed it."""
        def chat_stream(self, model, messages, *, options=None):
            for c in backend.chat_stream(model, messages, options=options):
                if c.done:
                    counters.update(c.raw or {})
                yield c

    res = probe_backend(_Spy(), alias, msgs, options=options)      # type: ignore[arg-type]
    if res.load_ms is None and counters.get("load_duration") is not None:
        res.load_ms = float(counters["load_duration"]) / 1e6
    return res, counters


def measure_local_model(backend: Backend, name: str, alias: str, *, num_ctx: int | None = None,
                        log: Callable[[str], None] | None = None) -> Measurement | None:
    """One (cold) or two (cold + warm) streamed requests → the model's measured row. None on failure."""
    log = log or (lambda s: None)
    opts = dict(ROUTED_DECODING, num_predict=PROBE_NUM_PREDICT)
    if num_ctx:
        opts["num_ctx"] = int(num_ctx)
    first, counters = _probe_with_counters(backend, alias, opts)
    if not first.ok:
        log(f"[{alias}] measurement failed: {first.error}")
        return None
    cold_load_ms = first.load_ms if (first.load_ms or 0) >= COLD_LOAD_MIN_MS else None
    warm, warm_counters = first, counters
    if cold_load_ms is not None:
        # the first call paid the load: measure again for the warm first-character time and rates
        log(f"[{alias}] cold load {cold_load_ms:.0f} ms — measuring warm")
        second, second_counters = _probe_with_counters(backend, alias, opts)
        if second.ok:
            warm, warm_counters = second, second_counters
    m = _row_from_probe(name, alias, warm, warm_counters, cold_load_ms)
    log(f"[{alias}] first char {warm.first_char_ms:.0f} ms, display {warm.display_cps or 0:.0f} chars/s, "
        f"in {m.row['sec_per_in_token']} s/tok, out {m.row['sec_per_out_token']} s/tok"
        if warm.first_char_ms is not None else f"[{alias}] measured (no visible text)")
    return m


@dataclass
class CalibrationState:
    """What has been measured on this machine and how the estimates are derived. Persisted as JSON."""
    reference: str | None = None            # HF name of the reference model
    ratio_in: float | None = None           # measured / shipped, input side
    ratio_out: float | None = None          # measured / shipped, output side
    measured: dict[str, str] = field(default_factory=dict)      # HF name → ISO time of its measurement
    ollama_version: str | None = None
    errors: dict[str, str] = field(default_factory=dict)        # HF name → last error

    def to_json(self) -> dict:
        return {"reference": self.reference, "ratio_in": self.ratio_in, "ratio_out": self.ratio_out,
                "measured": self.measured, "ollama_version": self.ollama_version, "errors": self.errors}

    @classmethod
    def from_json(cls, d: dict) -> CalibrationState:
        return cls(reference=d.get("reference"), ratio_in=d.get("ratio_in"), ratio_out=d.get("ratio_out"),
                   measured=dict(d.get("measured") or {}), ollama_version=d.get("ollama_version"),
                   errors=dict(d.get("errors") or {}))


class SpeedCalibrator:
    """Measures the routing candidates in the background and derives estimates for the rest.

    `effective_speed(pool, installed, params)` is the table the daemon should route with right now:
    measured rows as they are, the others scaled from the reference, each row tagged with `source`.
    """

    def __init__(self, *, shipped_csv: Path | None, config_dir: Path | None, num_ctx: int | None = None,
                 idle_s: float = DEFAULT_IDLE_S, clock: Callable[[], float] = time.time):
        self.shipped_csv = shipped_csv
        self.shipped: dict[str, dict] = load_speed_table(shipped_csv) if shipped_csv else {}
        self.config_dir = config_dir
        self.num_ctx = num_ctx
        self.idle_s = idle_s
        self.clock = clock
        self.state = self._load_state()
        self.measuring: str | None = None       # alias being measured right now
        self.last_request_at: float = 0.0       # the service sets this on every request
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._queue: list[tuple[str, str]] = []  # (mid, name) still to measure, in order
        # the config-dir table exists and has the current columns from the first moment, not only after
        # the next measurement (a machine with everything measured would otherwise keep an old table)
        self.ensure_table()

    # ── persistence ──
    @property
    def state_path(self) -> Path | None:
        return (self.config_dir / STATE_FILE) if self.config_dir else None

    @property
    def latest_path(self) -> Path | None:
        return (self.config_dir / "speed_latest.csv") if self.config_dir else None

    def _load_state(self) -> CalibrationState:
        p = self.state_path
        if p and p.exists():
            try:
                return CalibrationState.from_json(json.loads(p.read_text()))
            except (OSError, ValueError) as e:
                logger.warning("speed calibration state not read: %s", e)
        return CalibrationState()

    def _save_state(self) -> None:
        p = self.state_path
        if p is None:
            return
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(self.state.to_json(), indent=2))
        except OSError as e:
            logger.warning("speed calibration state not written: %s", e)

    # ── the estimates ──
    def ensure_table(self) -> None:
        """First write: start the config-dir table from the shipped one, so unmeasured models keep a row
        (the Monitor seeds its EWMA from it). Which rows are measurements is the state's business.

        A table that lacks columns the shipped one has (such as `overhead_ms`, the commercial rows'
        constant c) is rebuilt with the current columns: this machine's measured rows are kept as they
        are, and every other row is taken from the shipped table again.
        """
        p = self.latest_path
        if p is None:
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        if not self.shipped_csv or not self.shipped_csv.exists():
            return
        if not p.exists():
            p.write_bytes(self.shipped_csv.read_bytes())
            return
        with p.open(newline="") as f:
            header = next(csv.reader(f), [])
        if set(LATEST_FIELDS) <= set(header):
            return
        with p.open(newline="") as f:
            current = {r["model"]: r for r in csv.DictReader(f)}
        with self.shipped_csv.open(newline="") as f:
            shipped = {r["model"]: r for r in csv.DictReader(f)}
        rows = []
        for name in dict.fromkeys([*shipped, *current]):
            keep = name in self.state.measured and name in current
            src = current[name] if keep else (shipped.get(name) or current[name])
            rows.append({k: src.get(k, "") for k in LATEST_FIELDS})
        with p.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LATEST_FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        logger.info("speed table %s rebuilt with the current columns (%d rows, %d measured kept)",
                    p, len(rows), sum(1 for n in current if n in self.state.measured))

    def measured_rows(self) -> dict[str, dict]:
        """Rows measured on this machine, by HF name: in the config-dir table *and* recorded as measured
        in the state. The table also holds the shipped rows copied in on the first write (so the Monitor
        and `calibrate` keep a complete table), and a copied row is not a measurement."""
        p = self.latest_path
        if not (p and p.exists()):
            return {}
        rows = load_speed_table(p)
        return {n: r for n, r in rows.items() if n in self.state.measured}

    def effective_speed(self, pool: Pool, *, params: dict[str, float | None] | None = None) -> dict:
        """The table to route with: measured rows, else shipped × reference ratio, else by parameters.

        `params` maps HF name → parameter count for models with no shipped row (declared ones)."""
        measured = self.measured_rows()
        st = self.state
        out: dict[str, dict] = {}
        ref_row = measured.get(st.reference) if st.reference else None
        for meta in pool.meta_by_mid.values():
            name = meta["name"]
            if meta.get("provider", "ollama") != "ollama":
                continue                                  # commercial speed is the cloud's (contract §11.2)
            if name in measured:
                out[name] = {**measured[name], "source": SOURCE_MEASURED}
                continue
            shipped = self.shipped.get(name)
            if shipped and st.ratio_in is not None and st.ratio_out is not None:
                row = dict(shipped)
                for k, r in (("sec_per_in_token", st.ratio_in), ("sec_per_out_token", st.ratio_out)):
                    if row.get(k) is not None:
                        row[k] = row[k] * r
                # the derived rates follow; load time is left as shipped (disk and memory, not compute)
                if row.get("decode_tps") is not None and st.ratio_out:
                    row["decode_tps"] = row["decode_tps"] / st.ratio_out
                if row.get("prefill_tps") is not None and st.ratio_in:
                    row["prefill_tps"] = row["prefill_tps"] / st.ratio_in
                row["source"] = SOURCE_SCALED
                out[name] = row
                continue
            p_ref = (params or {}).get(st.reference) if st.reference else None
            p_me = (params or {}).get(name)
            if ref_row and p_ref and p_me and ref_row.get("sec_per_out_token") is not None:
                k = p_me / p_ref
                out[name] = {
                    "sec_per_in_token": (ref_row.get("sec_per_in_token") or 0.0) * k or None,
                    "sec_per_out_token": ref_row["sec_per_out_token"] * k,
                    "cold_load_ms": (ref_row.get("cold_load_ms") or 0.0) * k or None,
                    "source": SOURCE_PARAMS,
                }
                continue
            if shipped:
                out[name] = {**shipped, "source": SOURCE_NONE}     # no reference yet: shape only, flagged
        return out

    def summary(self, pool: Pool) -> dict:
        """For `status` and `/v1/status`: counts by source, the reference, what is being measured."""
        eff = self.effective_speed(pool)
        counts: dict[str, int] = {}
        for row in eff.values():
            counts[row.get("source", SOURCE_NONE)] = counts.get(row.get("source", SOURCE_NONE), 0) + 1
        ref_alias = next((m["alias"] for m in pool.meta_by_mid.values() if m["name"] == self.state.reference),
                         None)
        return {"reference": ref_alias,
                "ratio_in": self.state.ratio_in, "ratio_out": self.state.ratio_out,
                "by_source": counts, "measuring": self.measuring, "queued": len(self._queue),
                "ollama_version": self.state.ollama_version}

    # ── choosing what to measure ──
    @staticmethod
    def candidates(pool: Pool, installed_mids: Iterable[str]) -> list[tuple[str, str]]:
        """(mid, HF name) of the local routing candidates: installed pool models."""
        return [(m, pool.meta_by_mid[m]["name"]) for m in installed_mids
                if m in pool.meta_by_mid and pool.meta_by_mid[m].get("provider", "ollama") == "ollama"]

    @staticmethod
    def reference_of(pool: Pool, cands: list[tuple[str, str]]) -> tuple[str, str] | None:
        """The smallest candidate (lowest compute proxy = fewest parameters). Always the smallest, so
        the scaling direction is the same on every machine."""
        if not cands:
            return None
        return min(cands, key=lambda c: float(pool.meta_by_mid[c[0]].get("cost_input") or 0.0))

    def order(self, pool: Pool, cands: list[tuple[str, str]],
              loaded_aliases: Iterable[str]) -> list[tuple[str, str]]:
        """Reference first; then resident models (no load needed); then the rest, biggest first (in a
        light pool the daemon has no accuracy statistics, so size stands in for quality)."""
        ref = self.reference_of(pool, cands)
        loaded = set(loaded_aliases)
        rest = [c for c in cands if c != ref]
        rest.sort(key=lambda c: (0 if pool.alias_of(c[0]) in loaded else 1,
                                 -float(pool.meta_by_mid[c[0]].get("cost_input") or 0.0)))
        return ([ref] if ref else []) + rest

    def pending(self, pool: Pool, cands: list[tuple[str, str]], *,
                force: bool = False) -> list[tuple[str, str]]:
        """Candidates still without a measurement on this machine (all of them with `force`)."""
        return [c for c in cands if force or c[1] not in self.state.measured]

    # ── measuring ──
    def measure(self, backend: Backend, pool: Pool, mid: str, name: str, *,
                log: Callable[[str], None] | None = None) -> Measurement | None:
        """Measure one model, write its row, update the state (and the reference ratios if it is the
        reference). Returns the measurement, or None when the model could not be measured."""
        alias = pool.alias_of(mid)
        with self._lock:
            self.measuring = alias
        try:
            m = measure_local_model(backend, name, alias, num_ctx=self.num_ctx, log=log)
        finally:
            with self._lock:
                self.measuring = None
        if m is None:
            self.state.errors[name] = "measurement failed"
            self._save_state()
            return None
        if self.latest_path is not None:
            self.ensure_table()
            if m.row.get("cold_load_ms") is None:
                # the model was resident, so no load was observed this time: keep the load time the
                # table already has (a measured one, or the shipped one) instead of blanking it. A
                # value below the threshold is not a load (Ollama reports a few ms of "load" for a
                # resident model); fall back to the shipped value then.
                prev = (load_speed_table(self.latest_path).get(name) or {}).get("cold_load_ms")
                shipped = (self.shipped.get(name) or {}).get("cold_load_ms")
                for candidate in (prev, shipped):
                    if candidate is not None and candidate >= COLD_LOAD_MIN_MS:
                        m.row["cold_load_ms"] = candidate
                        break
            merge_csv(self.latest_path, [m.row], ["model"], LATEST_FIELDS)
        self.state.measured[name] = datetime.now().isoformat(timespec="seconds")
        self.state.errors.pop(name, None)
        if self.state.reference is None or self.state.reference == name:
            self._set_reference(name, m.row)
        self._save_state()
        return m

    def _set_reference(self, name: str, row: dict) -> None:
        shipped = self.shipped.get(name) or {}
        self.state.reference = name
        for key, attr in (("sec_per_in_token", "ratio_in"), ("sec_per_out_token", "ratio_out")):
            mine, theirs = row.get(key), shipped.get(key)
            setattr(self.state, attr, (mine / theirs) if (mine and theirs) else None)

    # ── the background loop ──
    def idle(self) -> bool:
        return (self.clock() - self.last_request_at) >= self.idle_s

    def enqueue(self, items: list[tuple[str, str]]) -> None:
        with self._lock:
            have = {c[0] for c in self._queue}
            self._queue.extend(c for c in items if c[0] not in have)

    def start(self, backend: Backend, pool_fn: Callable[[], Pool], on_measured: Callable[[], None],
              *, loaded_fn: Callable[[], list[str]] | None = None, log: Callable[[str], None] | None = None,
              version_fn: Callable[[], str] | None = None) -> threading.Thread:
        """Run the queue in a daemon thread: wait for idle, measure one, call `on_measured`, repeat."""
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=f"{PACKAGE_NAME}-speedcal", daemon=True,
                                        args=(backend, pool_fn, on_measured, loaded_fn, log, version_fn))
        self._thread.start()
        return self._thread

    def stop(self) -> None:
        self._stop.set()

    def run_once(self, backend: Backend, pool: Pool, on_measured: Callable[[], None], *,
                 log: Callable[[str], None] | None = None) -> bool:
        """Measure the next queued model (if idle). Returns False when the queue is empty."""
        with self._lock:
            if not self._queue:
                return False
            mid, name = self._queue.pop(0)
        self.measure(backend, pool, mid, name, log=log)
        on_measured()
        return True

    def _run(self, backend, pool_fn, on_measured, loaded_fn, log, version_fn) -> None:
        log = log or (lambda s: None)
        if version_fn is not None:
            with contextlib.suppress(Exception):
                self.state.ollama_version = version_fn()
        resident_before: list[str] = []
        with contextlib.suppress(Exception):
            resident_before = list(loaded_fn()) if loaded_fn else []
        while not self._stop.is_set():
            if not self.idle():
                self._stop.wait(1.0)
                continue
            try:
                if not self.run_once(backend, pool_fn(), on_measured, log=log):
                    break
            except Exception as e:  # noqa: BLE001 - measuring must never take the daemon down
                logger.warning("speed calibration step failed: %s", e)
                self._stop.wait(5.0)
        # put back what the user had resident, so the first real request after start is not a reload
        for alias in resident_before[:1]:
            with contextlib.suppress(BackendError):
                backend.chat(alias, [{"role": "user", "content": "OK"}], options={"num_predict": 1})
        self._save_state()
