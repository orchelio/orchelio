"""The router service: loads the brain once, answers `route` and `chat`, keeps the request log for
`explain`. HTTP-agnostic (app.py wraps it; tests call it directly with a FakeBackend).

Request flow for chat (contract §3):
  parse model alias → resolve priority (request → alias/preset → rules.default → built-in 4/3/3)
  → eligibility (installed ∩ target ∩ allow − deny) → core.route() → executor → record
  → response
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import logging
import os
import platform
import sys
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import httpx
import yaml

from orchelio.branding import (
    DOCS_URL,
    ENV_PREFIX,
    PACKAGE_NAME,
    PRODUCT_NAME,
    RESERVED_MODEL_ID,
    package_version,
)
from orchelio.schemas import DEFAULT_PRIORITY, Priority, Rules, parse_model_alias
from orchelio_core import route as core_route
from orchelio_core import utility
from orchelio_core.pool import Pool, load_pool, load_speed_table, routable_mids

from . import pool_manager, rule_models, rules_wizard, usage_stats
from . import speedcal as speedcal_mod
from .backend import Backend, BackendError, MultiBackend, OllamaBackend
from .cloud_client import (
    CloudClient,
    CloudQuotaExceeded,
    CloudUnavailable,
    PlanCache,
    quota_line,
    usd,
    when_utc,
)
from .executor import Executor, Outcome
from .glyphs import OK, WARN
from .monitor import Monitor
from .records import Record, RecordStore, compute_stats
from .settings import Settings

__all__ = ["Record", "Service", "ServiceError", "new_request_id"]

logger = logging.getLogger(__name__)


class ServiceError(Exception):
    """Maps to the contract's error envelope (code → HTTP status in app.py)."""

    def __init__(self, code: str, message: str, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


DEFAULT_CATEGORY = "GENERAL"   # used for dynamic routing when the classifier is not installed (base install)
BILLING_URL = f"{DOCS_URL}/dev/billing"     # where the balance is topped up and the choice is made
NO_BALANCE = "no_balance"      # the start of `fallback_reason` when the balance could not pay (§11.6)


def _by_price(pool: Pool, mids) -> list[str]:
    """`mids` from the cheapest to the most expensive: the input and the output price added one to one,
    through `utility.cost_pair` so that a local model's size and a commercial model's dollars are on one
    scale. Ties go by name, so the answer is the same on every run."""
    cands = [m for m in mids if m in pool.meta_by_mid]
    return sorted(cands, key=lambda m: (sum(utility.cost_pair(pool.meta_by_mid[m])), pool.alias_of(m), m))


_BACKEND_DEPS = {"laser": ("laserembeddings",), "onnx": ("onnxruntime", "tokenizers", "huggingface_hub"),
                 "m2v": ("model2vec",)}


def classifier_backend(path: Path) -> str | None:
    """The embedding backend named in the dispatcher JSON (None when the file is missing / not JSON)."""
    try:
        with open(path) as f:
            return str((json.load(f).get("embedding") or {}).get("backend") or "laser")
    except (OSError, ValueError):
        return None


def _classifier_available(settings: Settings) -> tuple[bool, str]:
    """(available, note). The dispatcher module imports its backend lazily, so check the dependencies
    of the backend the shipped file names. The ONNX backend is a standard dependency."""
    if settings.classifier == "off":
        return False, f"disabled by {ENV_PREFIX}CLASSIFIER=off"
    backend = classifier_backend(settings.dispatcher_file)
    if backend is None:
        return False, f"classifier file missing: {settings.dispatcher_file}"
    missing = [m for m in _BACKEND_DEPS.get(backend, ()) if importlib.util.find_spec(m) is None]
    if missing:
        hint = f"pip install {' '.join(missing)}"
        if "onnxruntime" in missing and sys.platform == "darwin" and platform.machine() == "x86_64" \
                and sys.version_info >= (3, 14):
            hint = "onnxruntime has no Intel-Mac wheel for Python 3.14; use Python 3.13 or older"
        return False, f"{backend} backend needs {', '.join(missing)}: {hint}"
    return True, backend


class _TimedDispatcher:
    """Wraps the dispatcher so the time spent classifying is known per request (thread-local). With
    `debug` set (ORCHELIO_CLASSIFY_DEBUG=on) it also prints what was classified and the answer — the
    one way to see what a tool really sends (when a tool's requests all come out GENERAL with a
    constant input length, something large and constant is in every request; this shows what)."""

    def __init__(self, inner, debug: Callable[[str], None] | None = None):
        self.inner = inner
        self.debug = debug
        self._tl = threading.local()

    def predict(self, texts):
        t0 = time.perf_counter()
        out = self.inner.predict(texts)
        self._tl.ms = getattr(self._tl, "ms", 0.0) + (time.perf_counter() - t0) * 1000
        if self.debug is not None:
            for text, cat in zip(texts, out, strict=True):
                head = text[:160].replace("\n", "⏎")
                self.debug(f"classify: {cat}  ({len(text)} chars) {head!r}")
        return out

    def take_ms(self) -> float:
        ms = getattr(self._tl, "ms", 0.0)
        self._tl.ms = 0.0
        return ms


class Service:
    def __init__(self, settings: Settings, *, backend: Backend | None = None, pool: Pool | None = None,
                 dispatcher=None, rules: Rules | None = None, store: RecordStore | None = None,
                 cloud: CloudClient | None = None, selector=None, gains_fn=None):
        self.settings = settings
        # Contract §11: the cloud selects; the tables stay there. `selector(features, pool,
        # max_alternatives=…) -> Plan` and `gains_fn(pool, active, missing)` are local stand-ins for the
        # cloud's selection and its "worth adding" list — None in the daemon, whose code holds neither;
        # tests inject them.
        self.selector = selector
        self.gains_fn = gains_fn
        key = settings.effective_cloud_api_key
        if cloud is not None:
            self.cloud: CloudClient | None = cloud
            # Two pool names have to agree: the one asked about (the client's) and the one the answer is
            # cached under (`Settings.cloud_models_cache`, from settings.cloud_pool). Production builds
            # the client from the setting below so they always do; an injected client can disagree, and
            # then the cache is written where nothing reads it. Saying so beats the silent version.
            asked = getattr(cloud, "pool_name", None)
            if asked and asked != settings.cloud_pool:
                logger.warning("cloud pool mismatch: the client asks for %r but the cache is keyed by "
                               "%r (settings.cloud_pool) — the refreshed list will not be read back",
                               asked, settings.cloud_pool)
        elif settings.routing == "local" or (settings.routing == "auto" and not key):
            self.cloud = None
        else:
            self.cloud = CloudClient(settings.cloud_url, key, pool_name=settings.cloud_pool,
                                     timeout_s=settings.cloud_timeout_s)
        # §11.6: the cloud's decisions survive restarts and are reused while the table
        # version, the monitor number and the lease still hold (see PlanCache)
        self.plan_cache = PlanCache(max_entries=5000, path=settings.plan_cache_file)
        self.cloud_state: dict = {}                 # the last /cloud/v1/status answer
        self._cloud_poll_stop = threading.Event()
        self._last_report_ts = 0.0            # the first tick sends a report (a heartbeat at least)
        # `no_balance` counts the AI Routing requests the balance could not pay; the ones that were
        # answered (not refused) are in `default` as well, because that is their plan source
        self.fallback_counts = {"cache": 0, "static": 0, "default": 0, "no_balance": 0}
        self._declared_unsupported = False       # set when the cloud refuses §11.2's `declared` fields
        self.models_refresh_note: str | None = None     # set by refresh_models_from_cloud
        # no classifier (disabled, file missing, backend deps missing) → GENERAL statistics + rules
        available, note = _classifier_available(settings)
        self.brain_available = dispatcher is not None or available
        self.classifier_note = "injected" if dispatcher is not None else note
        # One face over several backends, chosen per model (see MultiBackend). Until the commercial
        # backends are attached the map holds only Ollama. An injected backend (tests, CLI) is used
        # as-is and not wrapped.
        self._local_backend = backend or OllamaBackend(
            settings.ollama_url, keep_alive=settings.keep_alive,
            timeout=httpx.Timeout(connect=10.0, read=settings.backend_timeout_s, write=30.0, pool=10.0))
        self.backend = self._local_backend if backend is not None else MultiBackend(
            {self._local_backend.provider: self._local_backend}, default=self._local_backend,
            provider_of=self._provider_of_alias)
        self._commercial_timeout_s = float(settings.backend_timeout_s)
        # A *light* pool — the model list (cloud cache or the shipped bootstrap) + speed tables. The
        # statistics live on the cloud.
        self.pool = pool or self._load_pool()
        self._attach_commercial_backends()
        self._dispatcher = dispatcher            # lazy: the classifier is heavy; None → loaded on first need
        self._dispatcher_lock = threading.Lock()
        self._timed: _TimedDispatcher | None = None
        # The rules file is re-read when it changes (refresh_rules). `rules=` given by
        # a caller (a test, /v1/route's per-request rules) wins and is never replaced from disk.
        self._rules_lock = threading.Lock()
        self._rules_fixed = rules is not None
        # A rules file with a typo in it must not raise out of here: every command — `serve` included
        # — would exit with a Python traceback. It is kept as a reported problem instead: `serve` says
        # it at start, `status` puts it under Needs attention, `rules` prints where the mistake is.
        self.rules_error: str | None = None
        self.rules = rules if rules is not None else self._load_rules_reported(settings.effective_rules_file)
        self._rules_stamp = self._rules_signature()
        if rule_models.commercial_rows(self.rules):
            # a commercial model declared in rules.models (§7) is not in the table, so the vendor map
            # built above does not know it yet
            self._attach_commercial_backends()
        self.monitor = Monitor(cooldown_s=settings.cooldown_s, failure_threshold=settings.failure_threshold)
        # local speed measured on this machine; estimates for the rest (speedcal.py)
        self.speedcal = speedcal_mod.SpeedCalibrator(
            shipped_csv=settings.artifacts_dir / "speed_latest.csv", config_dir=settings.calibration_dir,
            num_ctx=settings.num_ctx, idle_s=settings.calibrate_idle_s)
        self.parallel = Monitor.parallel_ok()
        # `serve` sets this to print notes on its own terminal: the first request that
        # bypasses the routing, and every reload of the rules file. The message carries its own
        # glyph (glyphs.py) and `serve` colours it by that glyph.
        self.notice: Callable[[str], None] | None = None
        # `serve` sets this to print one line per finished request: a tool's user sees
        # only the answer, so the terminal is where "which LLM answered" has to appear.
        self.on_request: Callable[[Record], None] | None = None
        self._passthrough_noticed = False
        self.executor = Executor(self.pool, self.backend, test_timeout_s=settings.test_timeout_s,
                                 monitor=self.monitor, num_ctx=settings.num_ctx, parallel=self.parallel)
        self.executor.context_overrides = rule_models.context_overrides(self.rules)
        self.store = store or RecordStore(settings.effective_records_db)
        # §11.6: what the cloud last said about paying is kept across restarts, so that a daemon started
        # while the cloud cannot be reached still does what the account chose
        if self.cloud is not None and hasattr(self.cloud, "note_billing"):
            if self.cloud.billing is None:
                self.cloud.billing = self._load_billing()
            self.cloud.on_billing = self._save_billing
        self._puts_since_prune = 0
        # Which tools have sent requests (by fingerprint, never the text), for `rules init`'s
        # defaults and the one-line hint on `serve` / `status`. Persisted in the records DB's meta.
        self.tools_seen: dict[str, float] = self._load_tools_seen()
        self._tools_persisted: dict[str, float] = dict(self.tools_seen)
        self._tool_hinted: set[str] = set()
        self._prune()
        self._installed_cache: tuple[float, list[str]] = (0.0, [])
        self._shipped_cache: dict | None = None   # shipped rows by mid (connection fields)
        self._started = time.time()

    # ── loading ──
    def _load_pool(self) -> Pool:
        s = self.settings
        models_json = s.effective_models_json
        # the light pool: model list + speed tables. The statistics never leave the cloud
        return load_pool(models_json=models_json, speed_csv=s.speed_csv,
                         speed_by_task_csv=s.speed_by_task_csv,
                         version=pool_manager.pool_version_from_models_json(models_json))

    def _attach_commercial_backends(self) -> None:
        """Build one backend per commercial vendor in the pool and put them behind `MultiBackend`.

        Called after every pool load, because which vendors are present comes from the model table. Does
        nothing when a backend was injected (tests, CLI) or when the pool holds only local models.
        """
        mb = self.backend
        if not isinstance(mb, MultiBackend):
            return
        try:
            from .commercial import backends_for_pool
            # declared commercial models join the vendor map: a new model of a known vendor so that its
            # price and name reach that backend, a new vendor so that a backend exists at all (§7)
            rows = {**self.pool.meta_by_mid, **self._declared_commercial()}
            vendors = backends_for_pool(rows, self.settings.provider_key,
                                        timeout_s=self._commercial_timeout_s)
        except Exception as e:  # noqa: BLE001 - a bad commercial row must not stop a local-only daemon
            logger.warning("commercial backends not built: %s", e)
            return
        for b in list(mb.backends.values()):
            if b is not self._local_backend:
                with contextlib.suppress(Exception):
                    b.close()                    # replaced on a reload: let its connections go
        mb.backends = {self._local_backend.provider: self._local_backend, **vendors}
        if vendors:
            logger.info("commercial backends: %s", ", ".join(sorted(vendors)))

    def _declared_commercial(self) -> dict[str, dict]:
        """Pool-shaped rows for the commercial models declared in `rules.models` (§7), keyed by mid.

        A declared row of a vendor already in the table inherits that vendor's request shape, so the
        user only writes the model name and its price; a new vendor must say `backend` (and `base_url`
        for openai_compat) itself.
        """
        # `_attach_commercial_backends` runs once before the rules are loaded (the vendor map comes
        # from the model table), so this must not assume `self.rules` exists yet
        rows = rule_models.commercial_rows(getattr(self, "rules", None))
        if not rows:
            return {}
        by_provider: dict[str, dict] = {}
        for meta in self.pool.meta_by_mid.values():
            if meta.get("backend"):
                by_provider.setdefault(str(meta.get("provider") or ""), meta)
        out: dict[str, dict] = {}
        for alias, row in rows.items():
            known = by_provider.get(row["provider"])
            if not row.get("backend") and known:
                row = {**row, "backend": known.get("backend"), "base_url": known.get("base_url")}
            if not row.get("backend"):
                logger.warning("rules.models: %s/%s has no `backend` and %s is not in the table, so the "
                               "daemon cannot call it", row["provider"], alias, row["provider"])
                continue
            out[alias] = row
        return out

    def _provider_of_alias(self, alias: str) -> str:
        """Which vendor serves a backend-facing model name.

        Routing works in statistics ids, but a backend is called with the model's own name, so the
        lookup is by alias. A name that is not in the pool (a user's own Ollama model, passed through)
        is local. A commercial model declared in `rules.models` is found here too, or its request
        would go to Ollama.
        """
        for meta in self.pool.meta_by_mid.values():
            if meta.get("alias") == alias:
                return str(meta.get("provider") or "ollama")
        row = rule_models.commercial_rows(self.rules).get(alias)
        return str(row["provider"]) if row else "ollama"

    def provider_of_alias(self, alias: str) -> str:
        """Public form, for the HTTP layer's `provider` fields (contract §2 ModelRef)."""
        return self._provider_of_alias(alias)

    def _shipped_rows_by_mid(self) -> dict:
        """The rows shipped inside the package, keyed by statistics id. Cached after the first read."""
        if getattr(self, "_shipped_cache", None) is None:
            rows: dict[str, dict] = {}
            try:
                with self.settings.models_json.open() as f:
                    for r in json.load(f).get("models", []):
                        name, eff = r.get("name", ""), r.get("reason_effort", "")
                        mid = f"{name}_{eff}" if eff else name
                        rows[str(mid).split("/")[-1].strip()] = r
            except Exception as e:  # noqa: BLE001 - a missing or broken shipped file must not stop a refresh
                logger.debug("shipped models.json not read: %s", e)
            self._shipped_cache = rows
        return self._shipped_cache

    # How to reach a model is the daemon's business; what a model measures like is the cloud's.
    # These fields therefore survive a refresh instead of being overwritten by it.
    # `stream_usage` belongs here too: whether a vendor accepts `stream_options.include_usage` is a fact
    # about calling it, not about what it measures like. Left out, it would be dropped on every
    # refresh, and xAI and Google would stream with no usage at all, their token counts recorded as 0.
    CONNECTION_FIELDS = ("backend", "base_url", "attribution", "rpm", "concurrency", "stream_usage")

    def _merge_cloud_model(self, m: dict) -> dict:
        """One cloud model row → one models.json row.

        The cloud is the authority on the measured facts (price, context window, logprobs, the decoding
        the measurement used) and on `reason_effort`, which is part of the statistics key. The daemon is
        the authority on how to connect — which backend, which base URL, which attribution fields the
        vendor accepts, what rate the key allows — because the cloud never calls an LLM and does not hold
        provider keys. So those fields are taken from the shipped table, not from the answer.
        """
        name, eff = m["name"], m.get("reason_effort") or ""
        mid = f"{name}_{eff}" if eff else name
        shipped = self._shipped_rows_by_mid().get(str(mid).split("/")[-1].strip(), {})
        row = {"name": name, "alias": m["id"], "reason_effort": eff, "family": m.get("family"),
               "cost_input": m.get("cost_input"), "cost_output": m.get("cost_output"),
               "max_wq": m.get("max_wq"),
               "provider": m.get("provider") or shipped.get("provider") or "ollama",
               "cost_unit": m.get("cost_unit") or shipped.get("cost_unit"),
               "context_window": m.get("context_window") or shipped.get("context_window"),
               "decoding": shipped.get("decoding")}
        if m.get("logprobs") is not None:
            row["logprobs"] = m["logprobs"]
        elif shipped.get("logprobs") is not None:
            row["logprobs"] = shipped["logprobs"]
        # usable by name but never chosen (orchelio_core.pool.routable): the cloud says so; a cloud that
        # does not send the field leaves the shipped table's word in force
        if m.get("routing") is False or (m.get("routing") is None and shipped.get("routing") is False):
            row["routing"] = False
        for k in self.CONNECTION_FIELDS:
            if shipped.get(k) is not None:
                row[k] = shipped[k]
        for k in ("price_tiers", "price_until", "price_next"):
            if shipped.get(k) is not None:
                row[k] = shipped[k]
        return {k: v for k, v in row.items() if v is not None}

    def _connection_view(self, meta: dict[str, dict]) -> dict[str, list]:
        """Just the connection fields, per model: what has to match for the pool in memory to be current."""
        # ... and whether AI Routing may choose the model: a row that changed sides must not wait for a
        # restart either
        return {mid: [m.get(k) for k in self.CONNECTION_FIELDS] + [m.get("routing") is not False]
                for mid, m in meta.items()}

    def refresh_models_from_cloud(self) -> str | None:
        """§11.4: fetch the table's model list, cache it in the config dir, reload the pool when the
        version changed. Returns the new version, or None when the cloud did not answer / nothing changed.
        `models_refresh_note` says what happened in one line (for `serve` to print at start)."""
        self.models_refresh_note = None
        if self.cloud is None:
            return None
        try:
            body = self.cloud.models()
        except CloudUnavailable as e:
            logger.info("model list not refreshed: %s", e.message)     # `serve` prints the note below
            self.models_refresh_note = (f"model list not refreshed ({e.reason}: {e.message}); using version "
                                        f"{self.pool.version} ({len(self.pool.model_ids)} models)")
            return None
        version = str(body.get("pool_version") or "unknown")
        models = [self._merge_cloud_model(m) for m in body.get("models", [])]
        cache = self.settings.cloud_models_cache
        if cache is None or not models:
            return None
        from orchelio_core.pool import model_meta_from_list, write_models_json
        write_models_json(cache, version=version, models=models)
        have = {self.pool.alias_of(m) for m in self.pool.model_ids}
        # The cache is rewritten on every refresh, but the pool in memory is only rebuilt from it when
        # something it depends on changed. The connection fields belong in that test: a cache can
        # carry a stale way of calling a vendor (a missing `stream_usage`, say, so that xAI and Google
        # stream with no usage), and comparing only the version and the alias set would keep that
        # stale row for the whole run — the repaired cache would take effect one restart later.
        drifted = self._connection_view(model_meta_from_list(models)) != self._connection_view(
            self.pool.meta_by_mid)
        if version != self.pool.version or have != {m["alias"] for m in models} or drifted:
            self.pool = self._load_pool()
            self._attach_commercial_backends()   # which vendors are present comes from the new table
            self.executor.pool = self.pool
            self._installed_cache = (0.0, [])
            if self.speedcal._thread is not None:            # a model that appeared gets measured too
                try:
                    cands = self.speedcal.candidates(self.pool, self.installed_mids())
                    self.speedcal.enqueue(self.speedcal.pending(self.pool, cands))
                except ServiceError:
                    pass
            logger.info("model list %s from the cloud: %d models", version, len(models))
            self.models_refresh_note = f"model list {version} from the cloud ({len(models)} models, updated)"
            return version
        self.models_refresh_note = f"model list {version} from the cloud ({len(models)} models, unchanged)"
        return None

    @staticmethod
    def _load_rules(path: Path | None) -> Rules | None:
        if path is None:
            return None
        # utf-8 explicitly: the example has 翻訳 in it, and Windows does not default to UTF-8
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return Rules.model_validate(data)

    def _load_rules_reported(self, path: Path | None) -> Rules | None:
        """`_load_rules`, but a file that cannot be read becomes `rules_error` instead of an exception."""
        try:
            return self._load_rules(path)
        except Exception as e:
            from . import rules_check
            try:
                text = path.read_text(encoding="utf-8") if path else ""
            except OSError:
                text = ""
            self.rules_error = f"{path} was not read ({rules_check.summary_error(text, e)})"
            return None

    def _note(self, message: str) -> None:
        """One line on the terminal running `serve` (nothing when the CLI did not set a printer)."""
        if self.notice is not None:
            self.notice(message)

    def _rules_signature(self) -> tuple[int, int] | None:
        """(modification time, size) of the rules file, or None when there is no file."""
        path = self.settings.rules_path
        if path is None:
            return None
        try:
            st = path.stat()
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    def refresh_rules(self) -> None:
        """Re-read `routing_rules.yaml` when it changed, so an edit takes effect on the next request.

        Read once at start, the file would need a restart for every edit, and nothing on the screen
        would say that the rules in force are the old ones. So every request compares the file's
        modification time and size (one stat(), well under 0.1 ms) and re-reads it when they moved.

        Three cases deserve care. A file that does not parse leaves the rules in force untouched and
        warns once per version of the file, because dropping a user's rules over a typo would change
        where their requests go. A file of zero bytes is an editor in the middle of saving, so it is
        ignored until it has content (an empty YAML document would otherwise read as "no rules"). A
        file that was deleted does mean "no rules", and says so.
        """
        if self._rules_fixed:
            return
        sig = self._rules_signature()
        if sig == self._rules_stamp:
            return
        with self._rules_lock:
            if sig == self._rules_stamp:          # another request got there first
                return
            path = self.settings.rules_path
            if sig is None:
                self._apply_rules(None, sig, f"{WARN} {path} is gone — no rules now, every request "
                                             "is routed")
                return
            if sig[1] == 0:                       # mid-save: look again on the next request
                return
            try:
                rules = self._load_rules(path)
            except Exception as e:                # YAML syntax, a bad regex, an unknown field, …
                self._rules_stamp = sig           # do not parse it again until the file changes
                from . import rules_check
                try:
                    text = path.read_text(encoding="utf-8")
                except OSError:
                    text = ""
                reason = rules_check.summary_error(text, e)[:300]
                self.rules_error = f"{path} was not read ({reason})"
                self._apply_rules(self.rules, sig, f"{WARN} {self.rules_error} — the rules in force "
                                                   "are unchanged", keep=True)
                return
            n = len(rules.routes or []) if rules is not None else 0
            fb = getattr(rules, "fallback", "dynamic")
            fb_s = "dynamic" if fb == "dynamic" else f"fixed ({getattr(fb, 'model', fb)})"
            self._apply_rules(rules, sig, f"{OK} {path} reloaded: {n} route(s), fallback {fb_s}")

    def _apply_rules(self, rules: Rules | None, sig: tuple[int, int] | None, note: str,
                     *, keep: bool = False) -> None:
        """Put `rules` in force (the executor's context windows come from them too) and say so once."""
        if not keep:
            before = set(rule_models.commercial_rows(self.rules))
            self.rules = rules
            self._rules_stamp = sig
            self.rules_error = None               # this version reads, so the old complaint is done
            self.executor.context_overrides = rule_models.context_overrides(self.rules)
            if set(rule_models.commercial_rows(self.rules)) != before:
                self._attach_commercial_backends()   # a declared vendor / model appeared or went away
        self._note(note)

    @property
    def dispatcher(self):
        if not self.brain_available:
            return None
        if self._dispatcher is None:
            with self._dispatcher_lock:
                if self._dispatcher is None:
                    from orchelio_core import dispatcher as d
                    d.configure_cache_dir(self.settings.effective_cache_dir)
                    self._dispatcher = d.load_dispatcher(self.settings.dispatcher_file)
        return self._dispatcher

    def installed_mids(self, max_age_s: float = 5.0) -> list[str]:
        """Pool mids whose alias is installed in the backend (cached briefly)."""
        ts, cached = self._installed_cache
        if time.time() - ts < max_age_s:
            return cached
        try:
            aliases = set(self.backend.list_models())
        except BackendError as e:
            raise ServiceError("backend_unavailable", str(e)) from e
        mids = [m for m in self.pool.model_ids if self.pool.alias_of(m) in aliases]
        self._installed_cache = (time.time(), mids)
        return mids

    def installed_aliases(self) -> list[str]:
        try:
            return list(self.backend.list_models())
        except BackendError as e:
            raise ServiceError("backend_unavailable", str(e)) from e

    # ── priority resolution (contract §3 order) ──
    def resolve_priority(self, explicit: Priority | dict | None, alias_priority: Priority | None) -> dict:
        if explicit is not None:
            p = explicit if isinstance(explicit, Priority) else Priority.model_validate(explicit)
        elif alias_priority is not None:
            p = alias_priority
        elif self.rules is not None and self.rules.default_priority is not None:
            p = self.rules.default_priority
        else:
            p = DEFAULT_PRIORITY
        return {"quality": p.quality, "cost": p.cost, "speed": p.speed}

    # ── routing ──
    def plan_for(self, messages: list[dict], priority: dict, *, rules: Rules | None = None,
                 target: list[str] | None = None, tests: list[str] | None = None,
                 max_alternatives: int = 3, streaming: bool = False) -> core_route.Plan:
        """`streaming` says the answer goes to a reader as it is produced, so the
        speed axis becomes what the reader feels — the wait ends at the first visible character — instead
        of the completion time (orchelio_core.utility.felt_time_sec). It reaches the cloud in the request
        and is part of the plan cache's key, so the same shape streamed and not streamed are two
        decisions. `/v1/route` (an explanation, not an execution) leaves it false."""
        rules = rules if rules is not None else self.rules
        self._note_tool(messages)
        # tripped models are not candidates; time estimates use observed rates + reload penalty
        excluded = self.monitor.excluded()
        installed = [m for m in self.installed_mids() if m not in excluded]
        self.monitor.refresh_loaded(self.backend)
        pool = replace(self.pool, speed_by_name=self.monitor.adjusted_speed(self._pool_with_machine_speed()))
        # contract §7 rules.models: user-declared models join the pool with their own quality estimate
        if rule_models.declared(rules):
            try:
                pool = rule_models.pool_with_rule_models(pool, rules)
            except rule_models.RuleModelError as e:
                raise ServiceError("invalid_request", str(e)) from e
            # a declared local model must be installed in Ollama; a declared commercial one needs a key
            # for its vendor
            aliases = set(self.installed_aliases())
            keyed = {p for p, src in self.settings.provider_key_sources().items() if src}
            for m in pool.model_ids:
                if m in self.pool.meta_by_mid or m in excluded:
                    continue
                meta = pool.meta_by_mid.get(m) or {}
                provider = str(meta.get("provider") or "ollama")
                usable = (pool.alias_of(m) in aliases if provider == "ollama"
                          else (provider in keyed or bool(self.settings.provider_key(provider))))
                if usable:
                    installed.append(m)
        disp = self.dispatcher
        if disp is not None:
            if self._timed is None or self._timed.inner is not disp:
                debug = ((lambda m: print(m, file=sys.stderr, flush=True))
                         if self.settings.classify_debug else None)
                self._timed = _TimedDispatcher(disp, debug=debug)
            disp = self._timed
            disp.take_ms()                       # reset this thread's counter
        selector = None
        if self.cloud is not None:
            # A confidence gate needs per-token logprobs. Ollama returns them on request (backend.py);
            # whether a model can is a property of the model, not of one backend — all four
            # commercial models answer no, so their rows carry `logprobs: false`. The gate is offered
            # only while at least one model in the pool can supply them.
            loaded = set(self.monitor.loaded)
            conf = (bool(getattr(self.backend, "supports_logprobs", True))
                    and any(m.get("logprobs", True) for m in self.pool.meta_by_mid.values()))

            def selector(features, pool_, *, max_alternatives):
                return self._select_with_fallback(features, pool_, rules=rules, loaded=loaded,
                                                  conf_supported=conf, max_alternatives=max_alternatives)
        elif self.selector is not None:
            selector = self.selector                 # a local stand-in for the cloud (tests)
        else:
            # Without a cloud API key: no selection on this machine → rules, then the cheapest installed
            # model (the same tail as an outage). `status` says how to get a key.
            def selector(features, pool_, *, max_alternatives):
                return self._fallback_plan(features, pool_, rules=rules,
                                           reason=f"no cloud API key: run {PACKAGE_NAME} login "
                                                  "<cloud API key>",
                                           why="no cloud API key")
        try:
            plan = core_route.route(messages, priority, pool, disp, rules=rules,
                                    installed=installed, target=target, tests=tests,
                                    max_alternatives=max_alternatives,
                                    default_category=None if self.brain_available else DEFAULT_CATEGORY,
                                    selector=selector, streaming=streaming)
        except core_route.NoCandidates as e:
            raise ServiceError("no_candidates", str(e)) from e
        plan.classify_ms = disp.take_ms() if disp is not None else 0.0
        if excluded:
            # `pool` (not self.pool) so a declared model that tripped the breaker is named too; a plan that
            # came from the cache already carries the note, and an empty name list is not worth a note
            names = ", ".join(pool.alias_of(m) for m in sorted(excluded) if m in pool.meta_by_mid)
            tag = f"(temporarily excluded after failures: {names})"
            if names and tag not in plan.rationale:
                plan = replace(plan, rationale=f"{plan.rationale} {tag}")
        return plan

    def _select_with_fallback(self, features, pool: Pool, *, rules: Rules | None, loaded: set[str],
                              conf_supported: bool, max_alternatives: int) -> core_route.Plan:
        """Contract §11.6: cloud → (fresh cache within ttl) → on failure: stale cache → static
        (rules.fallback naming a model) → default (the cheapest candidate). Never raises for a cloud
        problem; raises NoCandidates only when the cloud says so or nothing is eligible."""
        if not features.candidates:
            # nothing to choose from (a `target` that names an unusable model, or allow / deny left
            # nothing): say so here instead of asking the cloud to validate an empty list, which it
            # refuses with a 400 that reads like an outage
            raise core_route.NoCandidates("no eligible model: target / allow / deny / installed models "
                                          "left nothing to route to")
        key = PlanCache.key(features, loaded=loaded, conf_supported=conf_supported)
        now = time.time()
        # §11.6 step 0: the free requests are used and the balance is empty (as last heard from the
        # cloud). The account's choice decides, the kept decisions are not used, and the cloud is not
        # asked per request — the status poll notices a top-up or a new period. This also holds while
        # the cloud cannot be reached: what was last heard stays in force.
        empty = self._balance_empty(now)
        if empty is not None:
            return self._no_balance_plan(features, pool, empty)
        fresh = self.plan_cache.get(key, now=now, fresh=True)
        if fresh is not None:
            self.fallback_counts["cache"] += 1      # `status`: "since start: ... cache N" counts these too
            return replace(fresh, plan_source="cache", fallback_reason=None)
        features = self._without_unsupported_declared(features, pool)
        try:
            plan = self.cloud.route(features, pool, max_alternatives=max_alternatives, loaded=loaded,
                                    conf_supported=conf_supported)
            # the answer says what is current; entries made under these values are usable until
            # the status poll (refresh_cloud_state) reports a change
            self.plan_cache.set_current(plan.pool_version, plan.monitor_update_no, self.cloud.lease_until)
            self.plan_cache.put(key, plan, ttl_s=plan.ttl_s, now=now)
            return plan
        except CloudQuotaExceeded as e:
            reason = f"quota_exceeded: {e.message}"
            # the client noted what this answer said; the cloud said it just now, so it holds whatever
            # the end of the period it named
            said = getattr(self.cloud, "billing", None) or {}
            if said.get("state") == "empty":
                return self._no_balance_plan(features, pool, said)
        except CloudUnavailable as e:
            retry = self._without_unsupported_declared(features, pool) \
                if self._note_old_cloud(e, features, pool) else None
            # the cloud is older than this daemon: retry once without the declared commercial models,
            # unless they were the only candidates (then there is nothing to ask about — the fallback
            # chain below runs them, which is what `target: [a declared model]` wants)
            if retry is not None and retry.candidates:
                try:
                    plan = self.cloud.route(retry, pool, max_alternatives=max_alternatives, loaded=loaded,
                                            conf_supported=conf_supported)
                    self.plan_cache.set_current(plan.pool_version, plan.monitor_update_no,
                                                self.cloud.lease_until)
                    self.plan_cache.put(key, plan, ttl_s=plan.ttl_s, now=now)
                    return plan
                except (CloudUnavailable, core_route.NoCandidates) as again:
                    reason = f"{getattr(again, 'reason', 'no_candidates')}: {again}"
            else:
                reason = f"{e.reason}: {e.message}"

        stale = self.plan_cache.get(key, now=now, fresh=False)
        if stale is not None:
            self.fallback_counts["cache"] += 1
            return replace(stale, plan_source="cache", fallback_reason=reason)
        return self._fallback_plan(features, pool, rules=rules, reason=reason, why="cloud unavailable")

    # ── the free requests are used and the balance is empty (§11.6 step 0) ──
    def _balance_empty(self, now: float | None = None) -> dict | None:
        """The billing as last heard from the cloud when it says "empty", else None."""
        check = getattr(self.cloud, "balance_empty", None)
        return check(now) if check is not None else None

    def _load_billing(self) -> dict | None:
        try:
            saved = json.loads(self.store.meta_get("billing") or "null")
        except ValueError:
            return None
        return saved if isinstance(saved, dict) else None

    def _save_billing(self, billing: dict | None) -> None:
        with contextlib.suppress(Exception):       # a full disk must not fail the request
            self.store.meta_set("billing", json.dumps(billing))

    def _no_balance_plan(self, features, pool: Pool, billing: dict) -> core_route.Plan:
        """What the account chose for an AI Routing request the balance cannot pay: the cheapest
        candidate (the default), the most expensive one, or no answer (402). `rules.fallback` is not
        consulted — the choice is the account's, the same on all of its machines. Requests a rule
        sends to a fixed model never come here."""
        choice = billing.get("when_empty") or "cheapest"
        when = when_utc(billing.get("resets_at"))
        if choice == "reject":
            self.fallback_counts["no_balance"] += 1
            raise ServiceError(
                "payment_required",
                "The free AI Routing requests of this period are used and the balance is empty, and this "
                "account is set to refuse AI Routing requests in that case. Top up the balance, or change "
                f"the setting, at {BILLING_URL} . The free requests come back at {when}. Requests that "
                "your rules send to a fixed model are still answered.",
                {"billing_url": BILLING_URL, "resets_at": billing.get("resets_at")})
        by_price = _by_price(pool, features.candidates)
        if not by_price:
            raise core_route.NoCandidates("no eligible model: target / allow / deny / installed models left "
                                          "nothing to route to")
        order = by_price if choice == "cheapest" else by_price[::-1]
        mid = order[0]
        self.fallback_counts["no_balance"] += 1
        self.fallback_counts["default"] += 1
        word = "cheapest" if choice == "cheapest" else "most expensive"
        why = (f"static rule #{features.matched_rule + 1} → dynamic; " if features.matched_rule is not None
               else "")
        return core_route.Plan(
            kind="single", steps=[mid], single=mid, plan_source="default", alternatives=order[1:4],
            category=features.category, format=features.format, input_tokens=int(features.input_tokens),
            matched_rule=features.matched_rule,
            fallback_reason=(f"{NO_BALANCE}: the free requests of this period are used and the balance "
                             f"is empty"),
            rationale=f"{why}the free requests of this period are used and the balance is empty; no model "
                      f"selection, priority not applied: the {word} eligible model {pool.alias_of(mid)}, "
                      f"as this account chose (top up or change the choice at {BILLING_URL})")

    def no_balance_line(self, billing: dict) -> str:
        """One sentence for `status`: what happens to AI Routing requests now, and until when."""
        choice = billing.get("when_empty") or "cheapest"
        until = f"until the free requests come back at {when_utc(billing.get('resets_at'))} or you top up"
        if choice == "reject":
            return (f"AI Routing requests are refused (HTTP 402), as this account chose, {until}")
        by_price = _by_price(self.pool, routable_mids(self.pool, self.installed_mids()))
        word = "cheapest" if choice == "cheapest" else "most expensive"
        mid = (by_price if choice == "cheapest" else by_price[::-1])[0] if by_price else None
        now = f" (now: {self.pool.alias_of(mid)})" if mid else ""
        return (f"AI Routing requests go to the {word} model a request may use{now}, as this account "
                f"chose, {until}")

    def _note_old_cloud(self, e: CloudUnavailable, features, pool: Pool) -> bool:
        """True when the cloud refused the request because it does not know the `declared` fields a
        commercial declaration carries (contract §11.2). A cloud older than this daemon can refuse
        them: the daemon then leaves the declared commercial models out rather than letting the cloud
        weigh a price it cannot see."""
        if self._declared_unsupported or "declared" not in (e.message or ""):
            return False
        if not any(pool.meta_by_mid.get(m, {}).get("declared")
                   and str(pool.meta_by_mid[m].get("provider") or "ollama") != "ollama"
                   for m in features.candidates):
            return False
        self._declared_unsupported = True
        names = sorted(pool.alias_of(m) for m in features.candidates
                       if pool.meta_by_mid.get(m, {}).get("declared")
                       and str(pool.meta_by_mid[m].get("provider") or "ollama") != "ollama")
        self._note(f"{WARN} the cloud does not understand a self-declared commercial model yet "
                   f"({e.message[:120]}), so {', '.join(names)} is left out of AI Routing until the "
                   "cloud is updated. Rule-Based Routing still sends requests to it.")
        return True

    def _without_unsupported_declared(self, features, pool: Pool):
        """Drop the declared commercial candidates once the cloud has refused them."""
        if not self._declared_unsupported:
            return features
        keep = [m for m in features.candidates
                if not (pool.meta_by_mid.get(m, {}).get("declared")
                        and str(pool.meta_by_mid[m].get("provider") or "ollama") != "ollama")]
        return features if len(keep) == len(features.candidates) else replace(features, candidates=keep)

    def _fallback_plan(self, features, pool: Pool, *, rules: Rules | None, reason: str,
                       why: str) -> core_route.Plan:
        """The text-free tail of §11.6: static (rules.fallback naming a model) → default (the cheapest
        candidate). Without a selection nothing says a request needs a big model, so the default does
        not spend more than it must — the same side the account's default for an empty balance is on
        (`_no_balance_plan`). A user who wants another model here names it in `rules.fallback`."""
        common = dict(category=features.category, format=features.format,
                      input_tokens=int(features.input_tokens), matched_rule=features.matched_rule,
                      fallback_reason=reason)
        if features.matched_rule is not None:      # a `use: dynamic` rule sent us here (explain shows it)
            why = f"static rule #{features.matched_rule + 1} → dynamic; {why}"
        # runners-up, so the executor can fail over even without the cloud's ranking. `cost_pair` so a
        # local row's compute proxy and a commercial row's dollars are compared on one scale. A model the
        # user named in a rule fails over to the biggest first, as a rule-decided plan does
        # (orchelio_core.route); the default fails over to the next cheapest.
        by_size = sorted(features.candidates,
                         key=lambda m: -utility.cost_pair(pool.meta_by_mid[m])[1])

        def alternatives(chosen: str) -> list[str]:
            return [m for m in by_size if m != chosen][:3]

        fb = getattr(rules, "fallback", core_route.DYNAMIC)
        if fb != core_route.DYNAMIC:
            mid = core_route._resolve_mid(pool, fb)
            if mid in features.candidates:
                self.fallback_counts["static"] += 1
                return core_route.Plan(kind="single", steps=[mid], single=mid, plan_source="static",
                                       alternatives=alternatives(mid),
                                       rationale=f"{why}; rules.fallback → {pool.alias_of(mid)}", **common)
        by_price = _by_price(pool, features.candidates)
        if not by_price:
            raise core_route.NoCandidates("no eligible model: target / allow / deny / installed models left "
                                          "nothing to route to")
        mid = by_price[0]
        self.fallback_counts["default"] += 1
        return core_route.Plan(kind="single", steps=[mid], single=mid, plan_source="default",
                               alternatives=by_price[1:4],
                               rationale=f"{why}; no model selection, priority not applied: cheapest "
                                         f"eligible model {pool.alias_of(mid)} (set rules.fallback to choose "
                                         "another)",
                               **common)

    def provider_key_sources(self) -> dict[str, str | None]:
        """{vendor: where its key came from} for the four measured vendors and any vendor declared in
        `rules.models` — the environment variable's name, "file", or None. Never a key."""
        out = dict(self.settings.provider_key_sources())
        for row in rule_models.commercial_rows(getattr(self, "rules", None)).values():
            vendor = str(row.get("provider") or "")
            if vendor and vendor not in out:
                out[vendor] = "file" if self.settings.provider_key(vendor) else None
        return out

    def live_status(self) -> dict:
        """What only the running daemon knows (GET /v1/status): breaker exclusions, loaded models, plan
        sources since start, the cloud client's counters."""
        excluded = sorted(self.pool.alias_of(m) for m in self.monitor.excluded()
                          if m in self.pool.meta_by_mid)
        # keyed by alias (what the user sees), so `status` can say for how long and why
        detail = {self.pool.alias_of(m): d for m, d in self.monitor.excluded_detail().items()
                  if m in self.pool.meta_by_mid}
        return {"pid": os.getpid(), "started": self._started,
                "uptime_s": round(time.time() - self._started, 1),
                "pool_version": self.pool.version, "excluded": excluded, "excluded_detail": detail,
                "loaded": sorted(self.monitor.loaded), "speed": self.speedcal.summary(self.pool),
                "classifier": {"available": self.brain_available,
                                                                    "note": self.classifier_note},
                "cloud": self.cloud_status(),
                # Which vendors *this process* has a key for, and where each came from — never the key
                # itself. `status` runs in another shell, and its own environment can disagree with
                # the daemon's in both directions.
                "providers": self.provider_key_sources(),
                # Which configuration this process actually started with. A daemon started in a
                # shell that exported ORCHELIO_CONFIG_DIR reads a different config dir from the one
                # `status` runs in, and then nothing lines up — a key saved in one place, a daemon
                # reading another. `status` cannot see this from outside, so the running process has
                # to say it.
                "config": {"config_dir": str(self.settings.config_dir or ""),
                           "ollama_url": self.settings.ollama_url,
                           "cloud_url": self.settings.cloud_url,
                           "cloud_pool": self.settings.cloud_pool,
                           "models_json": str(self.settings.effective_models_json)}}

    def probe_daemon(self, timeout_s: float = 1.0) -> dict | None:
        """The live status of a daemon listening on this settings' host:port, or None when none runs."""
        # A daemon that listens beyond loopback (always, in a container) asks for the Daemon API Key on
        # every path but /healthz: without the key this probe got a 401 and `status` said "not running"
        # next to a daemon that was answering. And 0.0.0.0 is an address to listen on, not one to call.
        host = "127.0.0.1" if self.settings.host in ("0.0.0.0", "::") else self.settings.host
        url = f"http://{host}:{self.settings.port}/v1/status"
        key = self.settings.daemon_api_key
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            r = httpx.get(url, timeout=timeout_s, headers=headers)
            if r.status_code == 200:
                return r.json()
        except (httpx.HTTPError, ValueError):
            pass
        return None

    def cloud_status(self) -> dict:
        """For `status` / stats: mode, counts of plans by source, last error, quota, and the cache."""
        if self.cloud is None:
            return {"mode": "local"}
        return {"mode": "cloud", "url": self.cloud.url, "pool": self.cloud.pool_name,
                "counts": {**self.cloud.counts, **self.fallback_counts},
                "last_error": self.cloud.last_error, "quota": self.cloud.last_quota,
                "unreported": len(self.store.unreported(limit=100_000)),
                "cache": {"entries": len(self.plan_cache), "usable": self.plan_cache.usable(),
                          "version": self.plan_cache.version, "update_no": self.plan_cache.update_no,
                          "lease_until": self.plan_cache.lease_until},
                "state": self.cloud_state}

    def refresh_cloud_state(self) -> dict | None:
        """§11.5: one read of /cloud/v1/status — the table version, the monitor number,
        this key's lease and whether its usage reports look consistent. The cache learns what is
        current from it: entries made under an older version or number stop being used (but stay,
        for the outage fallback). Returns the answer, or None when the cloud did not answer."""
        if self.cloud is None:
            return None
        try:
            st = self.cloud.status()
        except (CloudUnavailable, CloudQuotaExceeded):
            return None
        versions = st.get("pool_versions") or {}
        self.plan_cache.set_current(versions.get(self.cloud.pool_name), st.get("monitor_update_no"),
                                    st.get("lease_until"))
        self.cloud_state = st
        return st

    def cloud_poll_interval(self, normal_s: float | None = None) -> float:
        """How long to wait before the next status read: the normal five minutes; one minute while the
        free requests are used and the balance is empty (a top-up or a new period brings AI Routing
        back within a minute); ten seconds while the account's choice is to refuse requests."""
        normal = self.settings.cloud_poll_s if normal_s is None else normal_s
        # the stored state, not `_balance_empty`: at the end of the period the daemon must keep reading
        # until the cloud says the free requests are back
        billing = getattr(self.cloud, "billing", None) or {}
        if billing.get("state") != "empty":
            return normal
        fast = self.settings.reject_poll_s if billing.get("when_empty") == "reject" \
            else self.settings.empty_poll_s
        return min(normal, fast)

    def start_cloud_poll(self, interval_s: float | None = None) -> threading.Thread | None:
        """`serve`: re-read the cloud state every `interval_s` (settings.cloud_poll_s) in a daemon
        thread, so a new table version or a monitor exclusion reaches the cache within minutes."""
        if self.cloud is None:
            return None
        interval = self.settings.cloud_poll_s if interval_s is None else interval_s
        # Short ticks, so that the faster cadence starts as soon as the balance is found empty and
        # not at the end of a five-minute wait that began before it.
        tick = max(0.001, min(interval, self.settings.reject_poll_s, self.settings.empty_poll_s))

        def loop() -> None:
            last = time.monotonic()
            while not self._cloud_poll_stop.wait(tick):
                if time.monotonic() - last >= self.cloud_poll_interval(interval):
                    last = time.monotonic()
                    self.refresh_cloud_state()

        t = threading.Thread(target=loop, name=f"{PACKAGE_NAME}-cloud-poll", daemon=True)
        t.start()
        return t

    def stop_cloud_poll(self) -> None:
        self._cloud_poll_stop.set()

    # ── usage reports (contract §11.8) ──
    def usage_report_body(self, records: list[Record]) -> dict:
        """Fold the unreported records into report items: one per (token, category, format, priority,
        kind) with a count and the first / last time. Nothing from the request text is in a record,
        so nothing from it is in a report."""
        items: dict[tuple, dict] = {}
        for r in records:
            pri = {"quality": int(r.priority.get("quality", 0)), "cost": int(r.priority.get("cost", 0)),
                   "speed": int(r.priority.get("speed", 0))}
            k = (r.plan_token, r.category, r.format, pri["quality"], pri["cost"], pri["speed"], r.plan_kind)
            it = items.get(k)
            at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(r.created))
            if it is None:
                items[k] = {"plan_token": r.plan_token, "n": 1, "category": r.category, "format": r.format,
                            "priority": pri, "kind": r.plan_kind or "single", "plan_source": "cache",
                            "first_at": at, "last_at": at}
            else:
                it["n"] += 1
                it["last_at"] = max(it["last_at"], at)
        prev = self.store.meta_get("usage_chain_head") or ""
        payload = json.dumps(list(items.values()), sort_keys=True, separators=(",", ":"))
        head = hashlib.sha256((prev + payload).encode()).hexdigest()
        return {"daemon": self.cloud.daemon if self.cloud else None, "chain_head": head,
                "items": list(items.values())}

    def report_usage(self) -> dict | None:
        """Send one report for everything answered from the cache since the last one. Records stay
        unreported when the cloud does not answer, and go with the next report. Returns the cloud's
        answer, None when there was nothing to send or the cloud did not take it."""
        if self.cloud is None:
            return None
        records = self.store.unreported()
        now = time.time()
        if not records and now - self._last_report_ts < self.settings.cloud_poll_s:
            return None
        # No cached use to report → a heartbeat (empty `items`) every cloud_poll_s. Without it a healthy
        # daemon that happens to answer nothing from its cache would never report at all, and the
        # cloud's "asks but never reports" check and the web's "last report" column would read it as old
        # or tampered. The cloud records the time of an empty report like any other.
        body = self.usage_report_body(records)
        try:
            resp = self.cloud.report_usage(body)
        except (CloudUnavailable, CloudQuotaExceeded) as e:
            logger.warning("usage report not taken (%s); %d request(s) stay queued", e, len(records))
            return None
        self._last_report_ts = now
        self.store.mark_reported([r.request_id for r in records])
        self.store.meta_set("usage_chain_head", body["chain_head"])
        if resp.get("lease_until"):
            self.plan_cache.set_current(None, None, resp["lease_until"])
        return resp

    def start_usage_reporter(self, interval_s: float | None = None) -> threading.Thread | None:
        if self.cloud is None:
            return None
        interval = self.settings.usage_report_s if interval_s is None else interval_s

        def loop() -> None:
            while not self._cloud_poll_stop.wait(interval):
                with contextlib.suppress(Exception):      # a report must never take the daemon down
                    self.report_usage()

        t = threading.Thread(target=loop, name=f"{PACKAGE_NAME}-usage-report", daemon=True)
        t.start()
        return t

    # ── usage statistics (contract §11.10) ──
    @property
    def usage_stats_on(self) -> bool:
        """Statistics are sent only with a Cloud API Key, and only while the setting is on."""
        return self.cloud is not None and bool(self.cloud.key) and self.settings.usage_stats

    def stats_report_body(self, records: list[Record]) -> dict:
        """What one statistics report carries: the sums of `usage_stats.fold`, and what kind of
        daemon this is. Nothing else."""
        daemon = {**(self.cloud.daemon if self.cloud else {}),
                  "install": usage_stats.install_kind(), "python": usage_stats.python_version()}
        return {"daemon": daemon, "items": usage_stats.fold(records, self.pool)}

    def report_stats(self) -> dict | None:
        """Send the statistics of the finished requests no report has counted yet. They stay
        uncounted when the cloud does not take the report, and go with the next one. Returns the
        cloud's answer, None when nothing was sent."""
        if not self.usage_stats_on:
            return None
        records = self.store.unreported_stats()
        if not records:
            return None
        try:
            resp = self.cloud.report_stats(self.stats_report_body(records))
        except (CloudUnavailable, CloudQuotaExceeded) as e:
            logger.info("usage statistics not taken (%s); %d request(s) stay queued", e, len(records))
            return None
        self.store.mark_stats_reported([r.request_id for r in records])
        return resp

    def start_stats_reporter(self, interval_s: float | None = None) -> threading.Thread | None:
        if not self.usage_stats_on:
            return None
        interval = self.settings.usage_stats_s if interval_s is None else interval_s

        def loop() -> None:
            while not self._cloud_poll_stop.wait(interval):
                with contextlib.suppress(Exception):      # statistics must never take the daemon down
                    self.report_stats()

        t = threading.Thread(target=loop, name=f"{PACKAGE_NAME}-usage-stats", daemon=True)
        t.start()
        return t

    def usage_stats_line(self) -> str:
        """The `status` line that says whether usage statistics are sent."""
        if self.settings.usage_stats:
            return (f"  usage statistics: on — daily counts only, never prompts or answers "
                    f"({DOCS_URL}/legal/privacy)")
        return f"  usage statistics: off ({ENV_PREFIX}USAGE_STATS=off)"

    @staticmethod
    def newer_version_line(newer: str) -> str:
        return (f"{WARN} {PRODUCT_NAME} {newer} is available (this is {package_version()}): "
                f"pip install -U {PACKAGE_NAME}, or pull the new Docker image")

    def newer_version(self) -> str | None:
        """The newer release the cloud named in its last status answer (§11.5), or None."""
        latest = (self.cloud_state or {}).get("latest_daemon_version")
        return usage_stats.newer_version(package_version(), latest)

    @property
    def classifier_warning(self) -> str | None:
        """What `serve` should say when there is no classifier (None when there is one, or when the user
        turned it off deliberately). Without it every request is treated as GENERAL."""
        if self.brain_available or self.settings.classifier == "off":
            return None
        return (f"no classifier ({self.classifier_note}) — requests will be routed without a category "
                f"(as GENERAL); `{PACKAGE_NAME} status` explains how to fix it")

    def warmup(self) -> float:
        """Load the classifier (the ONNX embedding model, a few seconds on CPU) now rather than on the
        first user request. Returns the seconds spent; 0 when there is no classifier. The text carries a
        timestamp so the embedding cache cannot short-circuit the load."""
        if not self.brain_available:
            return 0.0
        t0 = time.perf_counter()
        try:
            self.dispatcher.predict([f"warm up {time.time():.0f}"])
        except Exception as e:  # noqa: BLE001 - a warm-up failure must not stop the server
            logger.warning("classifier warm-up failed: %s", e)
        return time.perf_counter() - t0

    # ── pool management ──
    def pool_status(self, *, with_context: bool = True) -> pool_manager.PoolStatus:
        """In cloud mode the "worth adding" suggestions come from the cloud (it has the statistics)."""
        suggestions = None
        if self.cloud is not None:
            try:
                installed = [a for a in self.backend.list_models()]
                body = self.cloud.models(installed=installed)
                from orchelio_core.suggest import ModelGain
                suggestions = [ModelGain.from_json(g) for g in body.get("suggestions") or []]
            except (BackendError, CloudUnavailable, KeyError, ValueError):
                suggestions = []
        return pool_manager.inspect(self.pool, self.backend, with_context=with_context,
                                    suggestions=suggestions, gains_fn=self.gains_fn)

    def pool_report(self) -> str:
        """The local half of `status`: Ollama, installed vs measured, what to pull, context, classifier,
        speed table, breaker state."""
        s = self.settings
        files = [s.effective_models_json, s.speed_csv, s.speed_by_task_csv, s.dispatcher_file]
        artifacts = {p.name: p.exists() for p in files}
        status = self.pool_status()
        report = pool_manager.doctor_report(status, self.pool, artifacts=artifacts,
                                            brain_available=self.brain_available, num_ctx=s.num_ctx,
                                            classifier_note=self.classifier_note)
        cal = s.speed_csv
        # measured rows are the state's business: the config-dir table exists from the first start (a copy
        # of the shipped one), so the file alone says nothing about this machine
        calibrated = bool(self.speedcal.state.measured)
        report += (f"\nSpeed table: {cal} "
                   f"({'calibrated on this machine' if calibrated else 'shipped defaults — run calibrate'})")
        note = self.speed_note()
        if note:
            report += "\n" + note[0].upper() + note[1:]
        report += ("\nParallel members: "
                   + ("yes (OLLAMA_NUM_PARALLEL ≥ 2)" if self.parallel else "no (one at a time)"))
        tripped = self.monitor.excluded()
        if tripped:
            report += "\nTemporarily excluded: " + ", ".join(self.pool.alias_of(m) for m in sorted(tripped))
        return report

    def status_report(self) -> tuple[str, int]:
        """The `status` command: one screen — local side, cloud, rules, last 24 h by plan
        source. Returns (text, exit code); the exit code is 1 when something needs attention."""
        self.refresh_rules()      # report the rules the next request would use
        s = self.settings
        problems: list[str] = []
        lines = [f"{PRODUCT_NAME} {package_version()} — config dir {s.config_dir or '(none)'}",
                 self.pool_report()]
        if self.cloud is not None and self.models_refresh_note:
            # The CLI fetches the list before reading it (cli._refresh_table); say whether
            # this screen shows the cloud's list or the cache, so a stale pool is not mistaken for the
            # cloud's current one
            lines.append(f"Model list: {self.models_refresh_note.removeprefix('model list ')}")
        status = self.pool_status(with_context=False)
        if not status.backend_reachable:
            problems.append("Ollama is not reachable")
        if not self.brain_available and self.settings.classifier != "off":
            problems.append(f"the classifier is not available ({self.classifier_note}) — requests are "
                            "routed without a category, so model selection is much weaker")

        # the running daemon (if any) knows things this process cannot: breaker exclusions, counters
        live = self.probe_daemon()
        if live is None:
            lines.append(f"Daemon: not running on {s.host}:{s.port} (start it with `{PACKAGE_NAME} serve`)")
        else:
            up = int(live.get("uptime_s") or 0)
            lines.append(f"Daemon: running on {s.host}:{s.port} (pid {live.get('pid')}, up {up // 3600}h "
                         f"{(up % 3600) // 60}m)")
            if live.get("excluded"):
                # Say how long and why. "rate-limited for 47 s" and "failed twice" ask different
                # things of the user (wait or spread the load vs look at the model).
                detail = live.get("excluded_detail") or {}
                if detail:
                    for alias in live["excluded"]:
                        d = detail.get(alias) or {}
                        err = str(d.get("last_error") or "")
                        why = ("rate-limited by the provider" if err.startswith("rate_limited")
                               else f"{d.get('failures', 0)} consecutive failure(s)")
                        lines.append(f"  temporarily excluded: {alias} for "
                                     f"{max(0, int(d.get('seconds_left') or 0))}s ({why})")
                else:
                    lines.append(f"  temporarily excluded after failures: {', '.join(live['excluded'])}")
            # The running daemon's own configuration, and whether it is the one this command reads.
            # They differ whenever the daemon was started in a shell with a different environment — a
            # daemon left over from a run that exported ORCHELIO_CONFIG_DIR answers requests while
            # reading keys and tables from somewhere else. It answers, so nothing looks wrong.
            # Reported here because `status` cannot see it from outside the process.
            # First, what the running daemon is measuring right now, which this process cannot know
            # (the background measurement lives in the daemon)
            sp = live.get("speed") or {}
            if sp.get("measuring"):
                lines.append(f"  measuring the speed of {sp['measuring']} now ({sp.get('queued', 0)} queued)")
            cfg = live.get("config") or {}
            if not cfg:
                # The daemon answers but does not report its configuration, which means it is running
                # older code than this command. That is exactly the case this check exists for: an old
                # daemon keeps answering, and nothing looks wrong because an answer is an answer.
                lines.append(f"  {WARN} this daemon does not report its configuration, so it is "
                             "running older code than this command")
                problems.append(f"the running daemon predates this command: restart it "
                                f"({PACKAGE_NAME} serve) so that it runs the code you have")
            if cfg:
                lines.append(f"  config dir {cfg.get('config_dir') or '(none)'}, "
                             f"models {Path(cfg.get('models_json', '')).name or '?'}, "
                             f"cloud {cfg.get('cloud_url')} pool {cfg.get('cloud_pool')}")
                mine = {"config_dir": str(s.config_dir or ""), "ollama_url": s.ollama_url,
                        "cloud_url": s.cloud_url, "cloud_pool": s.cloud_pool}
                drift = sorted(k for k, v in mine.items() if cfg.get(k) not in (None, v))
                if drift:
                    lines.append(f"  {WARN} the running daemon and this command disagree on "
                                 f"{', '.join(drift)} — it was started with a different environment")
                    problems.append(f"the running daemon uses a different {', '.join(drift)} than this "
                                    f"command: restart it in this shell ({PACKAGE_NAME} serve) or match "
                                    f"the environment, or you are looking at the wrong daemon")

        cs = self.cloud_status()
        # Which commercial vendors this machine can reach. A model whose vendor has no key cannot
        # be called, so saying it here is what explains an otherwise silent absence from the candidates.
        wanted = sorted({str(m.get("provider") or "ollama") for m in self.pool.meta_by_mid.values()}
                        - {"ollama"})
        if wanted:
            mine_src = self.provider_key_sources()
            live_src = (live or {}).get("providers") or None
            src = live_src or mine_src            # the running process knows what it actually holds
            have = [p for p in wanted if src.get(p)]
            missing = [p for p in wanted if not src.get(p)]
            lines.append("Provider keys: " + (", ".join(f"{p} ({src[p]})" for p in have) or "none")
                         + (f" — missing: {', '.join(missing)}" if missing else "")
                         + (" (as the running daemon has them)" if live_src else ""))
            if live_src:
                # e.g. a daemon started in a shell that exported OPENAI_API_KEY=local calls OpenAI and
                # fails, while `status` in another shell says "Provider keys: none"
                differ = sorted(p for p in set(mine_src) | set(live_src)
                                if bool(mine_src.get(p)) != bool(live_src.get(p)))
                if differ:
                    lines.append(f"  {WARN} this command's environment has different vendor keys "
                                 f"({', '.join(differ)}) — what counts is the daemon's, shown above")
            if missing:
                problems.append(f"no Provider API Key for {', '.join(missing)}, so those models "
                                f"cannot be used. Run `{PACKAGE_NAME} providers set <vendor>` in a "
                                "terminal and paste the key from that vendor's console")

        if cs["mode"] == "local":
            if self.selector is not None:
                lines.append("Cloud: not used (routing=local) — selection by the local selector")
            else:
                lines.append("Cloud: no cloud API key — no model selection: your rules, then the cheapest "
                             "installed model, answer every request")
                problems.append(f"no cloud API key: {PACKAGE_NAME} login <cloud API key> "
                                f"(get one at {DOCS_URL})")
        else:
            key = s.effective_cloud_api_key or ""
            shown = f"{key[:12]}…" if key else "(none)"
            try:
                st = self.cloud.status()
                q = st.get("quota") or {}
                lines.append(f"Cloud: reachable ({cs['url']}), cloud API key {shown}, "
                             f"{quota_line(q)}, pools {', '.join(st.get('pools') or [])}")
                b = st.get("billing") or {}
                if b:
                    price = int(b.get("price_micro") or 0)
                    left = int(b.get("balance_micro") or 0)
                    each = f" ({left // price:,} requests at {usd(price)} each)" if price > 0 else ""
                    lines.append(f"  balance: {usd(left)}{each}")
                lines.append(self.usage_stats_line())
                newer = usage_stats.newer_version(package_version(), st.get("latest_daemon_version"))
                if newer:
                    lines.append(f"  {self.newer_version_line(newer)}")
                empty = self._balance_empty()
                if empty is not None:
                    line = self.no_balance_line(empty)
                    lines.append(f"  {WARN} the free requests of this period are used and the balance is "
                                 f"empty: {line}")
                    problems.append("the free requests of this period are used and the balance is empty: "
                                    f"{line}. Top up, or change what happens, at {BILLING_URL}")
            except CloudUnavailable as e:
                lines.append(f"Cloud: NOT reachable ({e.reason}: {e.message}) — requests keep working via "
                             "the last plans, your rules, then the cheapest installed model")
                empty = self._balance_empty()
                if empty is not None:
                    # what was last heard stays in force while the cloud cannot be reached
                    lines.append(f"  {WARN} when the cloud last answered, the free requests of this period "
                                 f"were used and the balance was empty: {self.no_balance_line(empty)}")
                if e.reason in ("unauthorized", "key_revoked"):
                    problems.append(f"the cloud API key is missing or invalid: {PACKAGE_NAME} login "
                                    f"<cloud API key> (get one at {DOCS_URL})")
                else:
                    problems.append("the cloud is not reachable")
            # counters: the running daemon's when one answers the probe (the CLI process routes nothing
            # itself); otherwise this process's own (only meaningful in-process, e.g. tests)
            cache = cs.get("cache") or {}
            if cache.get("entries"):
                lease = cache.get("lease_until")
                lease_s = (f", lease until {time.strftime('%Y-%m-%d %H:%M', time.gmtime(lease))} UTC"
                           if lease else "")
                upd = cache.get("update_no")
                lines.append(f"  plan cache: {cache['entries']} decision(s) kept, {cache['usable']} usable "
                             f"without the cloud (table {cache.get('version') or '?'}, monitor "
                             f"{upd if upd is not None else '?'}{lease_s})")
            # models this machine could use that the plan does not include (§11.4)
            my_plan = str((cs.get("state") or {}).get("plan") or "")
            if my_plan:
                rank = {"free": 0, "pro": 1, "premium": 2}
                mine = rank.get(my_plan, 0)
                reserved = sorted(f"{m.get('alias')} ({m.get('min_plan')})"
                                  for m in self.pool.meta_by_mid.values()
                                  if rank.get(str(m.get("min_plan") or "free"), 0) > mine)
                if reserved:
                    lines.append(f"  not in the {my_plan} plan (not candidates): {', '.join(reserved)}")
            usage = (cs.get("state") or {}).get("usage") or {}
            if usage and usage.get("consistent") is False:
                problems.append("the cloud has seen this key ask for plans but never received a usage "
                                f"report from it: restart the daemon ({PACKAGE_NAME} serve) so that it "
                                "runs code that reports (contract §11.8)")
            live_cloud = (live or {}).get("cloud") or {}
            src = live_cloud if live_cloud.get("counts") else cs
            c = src["counts"]
            who = "daemon" if src is live_cloud else "this process"
            # the CLI's own counters are all zero when no daemon answered: saying so tells the user nothing
            if src is live_cloud or any(c.values()) or src.get("last_error"):
                lines.append(f"  {who} since start: cloud {c['cloud']}, cache {c['cache']}, "
                             f"static {c['static']}, default {c['default']}; cloud unavailable "
                             f"{c['unavailable']}, quota exceeded {c['quota_exceeded']}, "
                             f"balance empty {c.get('no_balance', 0)}"
                             + (f"; last error: {src['last_error']}" if src.get("last_error") else ""))

        if self.rules_error is not None:
            lines.append(f"Rules: {WARN} {self.rules_error}")
            problems.append(f"the rules file was not read, so your rules are not in force: "
                            f"{PACKAGE_NAME} rules says where the mistake is")
        elif self.rules is not None:
            n = len(self.rules.routes or [])
            fb = self.rules.fallback
            fb_s = "dynamic" if fb == "dynamic" else f"fixed ({getattr(fb, 'model', fb)})"
            lines.append(f"Rules: {s.effective_rules_file} — {n} route(s), fallback {fb_s}")
        else:
            where = f" — write {s.rules_path} to add some" if s.rules_path else ""
            if self.cloud is None and self.selector is None:
                lines.append("Rules: none (and no cloud API key: every request goes to the cheapest "
                             f"installed model){where}")
            else:
                lines.append(f"Rules: none (AI Routing for every request){where}")

        tools_line = self.tools_seen_line()
        if tools_line:
            lines.append(tools_line)

        recent = self.store.query(since=time.time() - 86400.0)
        routed = [r for r in recent if r.routed]
        by_src: dict[str, int] = {}
        for r in routed:
            by_src[r.plan_source or "local"] = by_src.get(r.plan_source or "local", 0) + 1
        errors = sum(1 for r in recent if r.error)
        src = ", ".join(f"{k} {v}" for k, v in sorted(by_src.items())) or "-"
        passthrough = len(recent) - len(routed)
        lines.append(f"Last 24 h: {len(recent)} request(s), routed {len(routed)} (plan from: {src}), "
                     f"pass-through {passthrough}, errors {errors}")
        # a daemon that only ever passes requests through is almost always a forgotten
        # reserved model id — the key is saved, so the intent was to route
        if passthrough >= 3 and not routed and self.settings.effective_cloud_api_key:
            problems.append(f"all {passthrough} requests in the last 24 h named a model directly, so "
                            f"nothing was routed — set model=\"{RESERVED_MODEL_ID}\" in your tool or code "
                            f"(the model that answered is in `{PACKAGE_NAME} explain <request id>`)")
        if problems:
            lines.append(f"{WARN} Needs attention:")
            lines += [f"  - {p}" for p in problems]
        return "\n".join(lines), (1 if problems else 0)

    def calibrate(self, *, mids: list[str] | None = None, n: int = 3,
                  log: Callable[[str], None] | None = None) -> dict:
        """Measure speed on this machine now (synchronously), write the table, reload the pool's rates.

        One or two streamed requests per model on the routed path (speedcal.py); `n` is accepted for
        the command line and ignored. With no `mids`, every installed routing candidate is measured,
        the reference (smallest) first."""
        out_dir = self.settings.calibration_dir
        if out_dir is None:
            raise ServiceError("invalid_request", "calibration needs a config dir to store its results")
        out_dir.mkdir(parents=True, exist_ok=True)
        cands = self.speedcal.candidates(self.pool, self.installed_mids())
        if mids is not None:
            wanted = set(mids)
            cands = [c for c in cands if c[0] in wanted]
        order = self.speedcal.order(self.pool, cands, self.monitor.loaded)
        measured, skipped = [], []
        for mid, name in order:
            if self.speedcal.measure(self.backend, self.pool, mid, name, log=log) is None:
                skipped.append(mid)
            else:
                measured.append(mid)
        self.reload_machine_speed()
        return {"measured": measured, "skipped": skipped, "latest": out_dir / "speed_latest.csv",
                "by_task": None}

    # ── speed measured on this machine (speedcal.py) ──
    def reload_machine_speed(self) -> None:
        """Re-read the config-dir speed table (after a measurement) into the pool."""
        p = self.speedcal.latest_path
        if p is not None and p.exists():
            self.pool.speed_by_name = load_speed_table(p)      # out_tok_by_task stays shipped

    def _pool_with_machine_speed(self) -> Pool:
        """The pool with the rates this machine should route with: measured rows as they are, the rest
        scaled from the reference (speedcal.effective_speed). Commercial rows are left to the cloud."""
        eff = self.speedcal.effective_speed(self.pool)
        if not eff:
            return self.pool
        merged = dict(self.pool.speed_by_name)
        merged.update(eff)
        return replace(self.pool, speed_by_name=merged)

    # ── tools seen, and what `rules init` needs to know about this machine ──

    def _load_tools_seen(self) -> dict[str, float]:
        try:
            raw = json.loads(self.store.meta_get("tools_seen") or "{}")
            return {str(k): float(v) for k, v in raw.items() if k in rules_wizard.PRESETS}
        except (ValueError, TypeError):
            return {}

    def _note_tool(self, messages: list[dict]) -> None:
        """Remember that a tool with a known fingerprint sent a request (the name and a timestamp,
        nothing of the text), and say once per run that a preset exists for it when the rules file
        has no section for it yet. The hint only ever points at a command; it changes no routing."""
        tool = rules_wizard.detect_tool(messages)
        if tool is None:
            return
        now = time.time()
        self.tools_seen[tool] = now
        if now - self._tools_persisted.get(tool, 0.0) > 60.0:      # one write a minute per tool
            self._tools_persisted[tool] = now
            try:
                self.store.meta_set("tools_seen", json.dumps(self.tools_seen))
            except Exception:
                logger.debug("tools_seen not persisted", exc_info=True)
        if tool in self._tool_hinted or self.notice is None:
            return
        self._tool_hinted.add(tool)
        text = self._rules_text()
        if rules_wizard.preset_in(text, tool) is None:
            p = rules_wizard.PRESETS[tool]
            self.notice(f"{WARN} {p.tool} detected ({p.summary}) — a measured preset for it exists: "
                        f"{PACKAGE_NAME} rules init --preset {tool}")

    def _rules_text(self) -> str | None:
        path = self.settings.rules_path
        try:
            return path.read_text(encoding="utf-8") if path is not None and path.exists() else None
        except OSError:
            return None

    def tools_seen_line(self) -> str | None:
        """For `status`: the tools seen in the last 7 days and whether their preset is in place."""
        now = time.time()
        seen = [n for n in rules_wizard.PRESET_ORDER if now - self.tools_seen.get(n, 0.0) < 7 * 86400.0]
        if not seen:
            return None
        text = self._rules_text()
        parts = []
        for n in seen:
            p = rules_wizard.PRESETS[n]
            if rules_wizard.preset_in(text, n) is not None:
                parts.append(f"{p.tool} (preset in place)")
            else:
                parts.append(f"{p.tool} (no preset yet: {PACKAGE_NAME} rules init --preset {n})")
        return "Tools seen (7 days): " + "; ".join(parts)

    def check_machine(self):
        """What `rules check` needs: installed local models, vendors with a key, measured aliases, the
        tools seen, whether AI Routing is available (rules_check.Machine)."""
        from . import rules_check
        try:
            aliases = set(self.installed_aliases())
        except ServiceError:
            aliases = set()
        meta = self.pool.meta_by_mid
        local = {m["alias"] for m in meta.values() if str(m.get("provider") or "ollama") == "ollama"}
        installed = {a for a in aliases if a not in meta or a in local or self.pool.mid_of_alias(a) is None}
        installed = {a for a in installed if self.pool.mid_of_alias(a) is None or a in local}
        keys = {p for p, src in self.settings.provider_key_sources().items() if src}
        # a vendor that exists only in rules.models has no environment variable, only a key file
        # (without this, `rules check` would keep saying "no key" after `providers set <vendor>`)
        for row in rule_models.commercial_rows(getattr(self, "rules", None)).values():
            vendor = str(row.get("provider") or "")
            if vendor and vendor not in keys and self.settings.provider_key(vendor):
                keys.add(vendor)
        now = time.time()
        seen = {n for n, ts in self.tools_seen.items() if now - ts < 7 * 86400.0}
        in_table = {str(m.get("provider") or "ollama") for m in meta.values() if m.get("backend")}
        return rules_check.Machine(
            installed=installed, providers_with_key=keys, measured={m["alias"] for m in meta.values()},
            providers_in_table=in_table,
            tools_seen=seen, has_cloud=self.cloud is not None or self.selector is not None,
            provider_of=lambda alias: (lambda mid: str(meta[mid].get("provider") or "ollama")
                                       if mid else None)(self.pool.mid_of_alias(alias)))

    def wizard_context(self) -> rules_wizard.Context:
        """Everything `rules init` shows or decides from: the routable models with a time estimate per
        category (measured here or not), installed models the tables do not know, the tools seen, and
        a `recommend` that asks the selector — the cloud when there is a key — what it would pick."""
        note = None
        try:
            installed = self.installed_mids()
            aliases = set(self.installed_aliases())
        except ServiceError as e:
            installed, aliases, note = [], set(), e.message
        pool = replace(self.pool, speed_by_name=self.monitor.adjusted_speed(self._pool_with_machine_speed()))
        eff = self.speedcal.effective_speed(self.pool)
        cands: list[rules_wizard.Candidate] = []
        for mid in installed:
            meta = pool.meta_by_mid[mid]
            provider = str(meta.get("provider") or "ollama")
            rates = pool.speed_by_name.get(meta["name"])
            measured: bool | None
            if provider == "ollama":
                measured = (eff.get(meta["name"]) or {}).get("source") == speedcal_mod.SOURCE_MEASURED
            else:
                measured = None
            seconds = {}
            for cat in rules_wizard.CATEGORIES:
                task = "code" if cat == "CODE" else "gen"
                out_tok = pool.out_tok_by_task.get((meta["name"], task)) or 150.0
                seconds[cat] = utility.model_time_sec(120.0, float(out_tok), rates)
            cands.append(rules_wizard.Candidate(alias=meta["alias"], provider=provider,
                                                size=float(meta.get("cost_output") or 0.0),
                                                seconds=seconds, measured=measured))
        known = {m["alias"] for m in pool.meta_by_mid.values()}
        unmeasured = sorted(a for a in aliases if a not in known)

        def recommend(category: str, priority: dict) -> tuple[list[str], str]:
            if not installed:
                return [], ""
            fmt = "code" if category == "CODE" else "gen"
            features = core_route.Features(category=category, format=fmt, input_tokens=120.0,
                                           priority=dict(priority), candidates=list(installed))
            try:
                if self.cloud is not None:
                    plan = self._select_with_fallback(features, pool, rules=None,
                                                      loaded=set(self.monitor.loaded), conf_supported=False,
                                                      max_alternatives=4)
                    if plan.plan_source in ("static", "default"):
                        return [], ""          # the cloud did not answer: nothing to recommend from
                elif self.selector is not None:
                    plan = self.selector(features, pool, max_alternatives=4)
                else:
                    return [], ""
            except (core_route.NoCandidates, ServiceError):
                return [], ""
            ranked = [m for m in [plan.single, *plan.alternatives] if m]
            seen_: list[str] = []
            for m in ranked:
                if m not in seen_:
                    seen_.append(m)
            return [pool.alias_of(m) for m in seen_], plan.rationale

        path = self.settings.rules_path
        assert path is not None
        return rules_wizard.Context(rules_path=path, candidates=cands, unmeasured=unmeasured,
                                    tools_seen=dict(self.tools_seen), recommend=recommend,
                                    has_cloud=self.cloud is not None or self.selector is not None,
                                    existing_text=self._rules_text(), backend_note=note)

    def speed_note(self) -> str | None:
        """One line for explain / status: how many local candidates are measured here, how many are
        estimates and from what. None when everything routed by speed is measured."""
        summ = self.speedcal.summary(self.pool)
        by = summ["by_source"]
        est = by.get(speedcal_mod.SOURCE_SCALED, 0) + by.get(speedcal_mod.SOURCE_PARAMS, 0)
        none = by.get(speedcal_mod.SOURCE_NONE, 0)
        if not est and not none:
            return None
        parts = [f"{by.get(speedcal_mod.SOURCE_MEASURED, 0)} local model(s) measured on this machine"]
        if est:
            r_in, r_out = summ["ratio_in"], summ["ratio_out"]
            scale = (f" (×{r_in:.2f} in, ×{r_out:.2f} out)" if r_in and r_out else "")
            parts.append(f"{est} estimated from {summ['reference']}{scale}")
        if none:
            parts.append(f"{none} on shipped defaults (no reference measured yet)")
        if summ["measuring"]:
            parts.append(f"measuring {summ['measuring']} now")
        return "speed: " + ", ".join(parts)

    def start_background_calibration(self, *, log: Callable[[str], None] | None = None,
                                     force: bool = False) -> int:
        """Queue the routing candidates not yet measured on this machine and measure them in a daemon
        thread while the daemon is idle. Returns how many were queued.
        `force` re-measures everything (an Ollama version change, or `calibrate`-like intent)."""
        if self.settings.calibration_dir is None:
            return 0
        try:
            cands = self.speedcal.candidates(self.pool, self.installed_mids())
        except ServiceError:
            return 0           # no Ollama: nothing to measure now; a later refresh will queue again
        version = None
        with contextlib.suppress(Exception):      # a version is a nicety; no Ollama answer is fine
            version = self._local_backend.version()
        if version and self.speedcal.state.ollama_version and version != self.speedcal.state.ollama_version:
            force = True       # a new Ollama can change every rate: measure again
        pending = self.speedcal.pending(self.pool, cands, force=force)
        self.monitor.refresh_loaded(self.backend)
        order = self.speedcal.order(self.pool, pending, self.monitor.loaded)
        self.speedcal.enqueue(order)
        if order:
            self.speedcal.start(self.backend, lambda: self.pool, self.reload_machine_speed,
                                loaded_fn=lambda: sorted(self.monitor.loaded), log=log,
                                version_fn=self._local_backend.version)
        return len(order)

    def route(self, messages: list[dict], priority: Priority | dict | None, *,
              rules: Rules | None = None, target: list[str] | None = None,
              max_alternatives: int = 3,
              request_id: str | None = None) -> tuple[str, core_route.Plan, dict]:
        """/v1/route: recommendation only. Returns (request_id, plan, resolved priority).

        `request_id` is the caller's own id when it sent one (contract §0); the record is keyed by it."""
        self.refresh_rules()      # an edited rules file takes effect here
        t0 = time.perf_counter()
        pri = self.resolve_priority(priority, None)
        rid = request_id_or_new(request_id)
        self.speedcal.last_request_at = time.time()
        try:
            plan = self.plan_for(messages, pri, rules=rules, target=target, max_alternatives=max_alternatives)
        except ServiceError as e:
            self._remember(Record(rid, time.time(), pri, True, error=f"{e.code}: {e.message}",
                                  router_ms=(time.perf_counter() - t0) * 1000))
            raise
        ms = (time.perf_counter() - t0) * 1000
        self._remember(Record(rid, time.time(), pri, True, plan_kind=plan.kind, category=plan.category,
                              format=plan.format, input_tokens=plan.input_tokens, single=plan.single,
                              alternatives=list(plan.alternatives), matched_rule=plan.matched_rule,
                              rationale=plan.rationale, router_ms=ms, total_ms=ms,
                              classify_ms=plan.classify_ms, plan_source=plan.plan_source,
                              fallback_reason=plan.fallback_reason, estimates=plan.estimates,
                              plan_token=plan.plan_token,
                              alias=self.pool.alias_of(plan.single) if plan.single else None))
        return rid, plan, pri

    # ── chat (route + execute) ──
    def chat(self, model: str, messages: list[dict], *, priority: Priority | dict | None = None,
             tests: list[str] | None = None, target: list[str] | None = None,
             stream: bool = False, options: dict | None = None, request_id: str | None = None,
             requested_effort: str | None = None, client: str = ""):
        """/v1/chat/completions. Returns (request_id, outcome_or_None, chunks_or_None, mid).
        `client` is the kind of tool that sent the request (usage_stats.client_family), for the record.
        Non-stream: outcome is set. Stream: for single plans chunks is an iterator and the caller
        records the outcome via `finish_stream`; for composite plans outcome is set and chunks is None.
        `options` are the request's generation options (Ollama names: num_predict, stop, temperature, …).
        `request_id` is the caller's own id when it sent one (contract §0)."""
        self.refresh_rules()      # an edited rules file takes effect here
        t0 = time.perf_counter()
        rid = request_id_or_new(request_id)
        try:
            alias = parse_model_alias(model)
        except ValueError as e:
            raise ServiceError("invalid_request", str(e)) from e

        if not alias.routed:
            return self._passthrough(rid, alias.model, messages, stream, t0, options,
                                     requested_effort=requested_effort, client=client)

        pri = self.resolve_priority(priority, alias.priority)
        rec = Record(rid, time.time(), pri, True, client=client, streamed=bool(stream))
        self.speedcal.last_request_at = time.time()
        try:
            plan = self.plan_for(messages, pri, target=target, tests=tests, streaming=bool(stream))
        except ServiceError as e:
            rec.error = f"{e.code}: {e.message}"
            rec.router_ms = rec.total_ms = (time.perf_counter() - t0) * 1000
            self._remember(rec)
            raise
        rec.router_ms = (time.perf_counter() - t0) * 1000
        rec.classify_ms = plan.classify_ms
        rec.plan_kind, rec.category, rec.format = plan.kind, plan.category, plan.format
        rec.input_tokens, rec.single = plan.input_tokens, plan.single
        rec.alternatives = list(plan.alternatives)
        rec.matched_rule, rec.rationale = plan.matched_rule, plan.rationale
        rec.plan_source, rec.fallback_reason = plan.plan_source, plan.fallback_reason
        rec.estimates = plan.estimates
        rec.plan_token = plan.plan_token
        options, effort_note = self._apply_effort(plan, options, requested_effort)
        if effort_note:
            rec.decision = effort_note

        try:
            if stream:
                outcome, chunks, mid = self.executor.execute_stream(plan, messages, fmt=plan.format,
                                                                    tests=tests, options=options)
            else:
                outcome = self.executor.execute(plan, messages, fmt=plan.format, tests=tests,
                                                options=options)
                chunks, mid = None, outcome.model
        except BackendError as e:
            rec.error = f"backend_unavailable: {e}"
            rec.total_ms = (time.perf_counter() - t0) * 1000
            self._remember(rec)
            raise ServiceError("backend_unavailable", str(e)) from e

        rec.chosen, rec.alias = mid, self.pool.alias_of(mid)
        if outcome is not None:
            self._fill_from_outcome(rec, outcome)
            rec.total_ms = (time.perf_counter() - t0) * 1000
        # a stream is not over yet: `finish_stream` writes the final record (and prints the line)
        self._remember(rec, final=outcome is not None)
        return rid, outcome, chunks, mid

    def finish_stream(self, request_id: str, *, text_len: int, prompt_tokens: int | None,
                      completion_tokens: int | None, started: float, error: str | None = None,
                      ttft_ms: float | None = None) -> None:
        rec = self.store.get(request_id)
        if rec is None:
            return
        rec.total_ms = (time.perf_counter() - started) * 1000
        rec.ttft_ms = ttft_ms
        rec.decision = "single (streamed)"
        rec.calls = [{"alias": rec.alias, "ms": rec.total_ms - rec.router_ms, "prompt_tokens": prompt_tokens,
                      "completion_tokens": completion_tokens, "note": f"{text_len} chars"}]
        if error:
            rec.error = error
        note = self.speed_note()              # same line explain shows for a non-streamed request
        if note and note not in rec.trace:
            rec.trace.append(note)
        self._remember(rec)

    def _apply_effort(self, plan, options: dict | None, requested: str | None) -> tuple[dict | None, str]:
        """Whose reasoning effort is used, and what to say about it.

        The rule is one line: **the effort follows whoever chose the model.** AI Routing picked it from
        the table, and the table's accuracy and cost are the numbers for the effort it was measured at,
        so a different effort would make the plan's own estimates describe another model — the table's
        effort wins and the caller is told once. Everywhere else the model was chosen outside the table
        (a rule's fixed `use`, `rules.fallback`, the cheapest installed model, or a request that named the
        model), so the caller's effort is honoured.

        Local models have no such notion; Ollama has no effort at all.
        """
        if not requested:
            return options, ""
        mid = plan.single or (plan.steps[0] if plan.steps else None)
        meta = self.pool.meta_by_mid.get(mid or "", {})
        if str(meta.get("provider") or "ollama") == "ollama":
            return options, ""
        alias = self.pool.alias_of(mid) if mid else (mid or "?")
        table = str((meta.get("decoding") or {}).get("effort") or "")
        if plan.plan_source in ("cloud", "cache"):
            if table and requested != table:
                self._note_effort(alias, requested, table)
                return options, (f"reasoning effort {requested!r} was requested; AI Routing calls {alias} "
                                 f"at {table!r}, which is the effort its measured accuracy and cost "
                                 "belong to")
            return options, ""
        o = dict(options or {})
        o["effort"] = requested
        return o, f"{alias} called at reasoning effort {requested!r} as requested"

    def _note_effort(self, alias: str, requested: str, table: str) -> None:
        """Say it once per (model, requested effort) per start — the same restraint as the note about a
        request that named a model and so skipped routing."""
        seen = getattr(self, "_effort_noted", None)
        if seen is None:
            seen = self._effort_noted = set()
        if (alias, requested) in seen:
            return
        seen.add((alias, requested))
        self.notice(f"{WARN} a request asked for reasoning effort {requested!r}, but AI Routing calls "
                    f"{alias} at {table!r} — the measured accuracy and cost in the table are for that "
                    f"effort. Each model's effort is listed at {DOCS_URL}/dev/models. Name the model "
                    "yourself (or send it to a fixed model with a rule) to choose the effort.")

    def _passthrough(self, rid: str, model: str, messages: list[dict], stream: bool, t0: float,
                     options: dict | None = None, *, requested_effort: str | None = None,
                     client: str = ""):
        if model not in self.installed_aliases():
            # A commercial model is in the table but is not offered while its vendor has no key.
            # Saying only "not installed" sends the user looking for the wrong thing, so name the key.
            vendor = self._provider_of_alias(model)
            known = any(m.get("alias") == model for m in self.pool.meta_by_mid.values())
            if known and vendor != "ollama" and not self.settings.provider_key(vendor):
                raise ServiceError("model_not_found",
                                   f"model {model!r} needs an API key for {vendor}: run "
                                   f"`{PACKAGE_NAME} providers set {vendor}` (then restart the daemon)")
            raise ServiceError("model_not_found", f"model {model!r} is not installed and is not "
                               f"{RESERVED_MODEL_ID!r}")
        mid = self.pool.mid_of_alias(model) or model
        self._notice_passthrough(model)
        rec = Record(rid, time.time(), {}, False, chosen=mid, alias=model, client=client,
                     streamed=bool(stream))
        # pass-through = "as if you called the vendor yourself": its own defaults (temperature, thinking),
        # plus num_ctx — and the caller's reasoning effort when they sent one, since nothing here was
        # chosen from the table. Ollama drops the key; the commercial backends prefer it.
        opts = {"num_ctx": self.settings.num_ctx, **(options or {})}
        if requested_effort:
            opts["effort"] = requested_effort
            rec.decision = f"{model} called at reasoning effort {requested_effort!r} as requested"
        try:
            if stream:
                gen = self.backend.chat_stream(model, messages, options=opts)
                rec.router_ms = (time.perf_counter() - t0) * 1000
                self._remember(rec, final=False)     # finish_stream writes the final record
                return rid, None, gen, mid
            c = self.backend.chat(model, messages, options=opts)
        except BackendError as e:
            rec.error = f"backend_unavailable: {e}"
            self._remember(rec)
            raise ServiceError("backend_unavailable", str(e)) from e
        out = Outcome(model=mid, text=c.text, kind="passthrough", decision="pass-through", alias=model,
                      prompt_tokens=c.prompt_tokens or 0, completion_tokens=c.completion_tokens or 0,
                      total_ms=c.total_ms or 0.0)
        rec.total_ms = (time.perf_counter() - t0) * 1000
        rec.decision = "pass-through"
        rec.calls = [{"alias": model, "ms": c.total_ms or rec.total_ms, "prompt_tokens": c.prompt_tokens,
                      "completion_tokens": c.completion_tokens, "note": ""}]
        self._remember(rec)
        return rid, out, None, mid

    def _notice_passthrough(self, model: str) -> None:
        """Say once, on the terminal running `serve`, that this request was not routed.

        Someone who changes only the base URL and leaves their old model name gets a working answer
        from that model, and nothing else tells them the router never looked at the request. The note
        is printed once per process, never per request.
        """
        if self._passthrough_noticed or self.notice is None:
            return
        self._passthrough_noticed = True
        self.notice(f'{WARN} a request asked for "{model}" by name, so it went straight to that '
                    f'model — no '
                    f'classification, no selection. Use model="{RESERVED_MODEL_ID}" to let the router '
                    f'choose (this note is shown once per start).')

    # ── records ──
    def _fill_from_outcome(self, rec: Record, out: Outcome) -> None:
        rec.decision = out.decision
        rec.plan_kind = out.kind
        rec.calls = [{"alias": c.alias, "ms": c.ms, "prompt_tokens": c.prompt_tokens,
                      "completion_tokens": c.completion_tokens, "note": c.note} for c in out.calls]
        rec.trace = list(out.trace)
        note = self.speed_note()
        if note:
            rec.trace.append(note)

    def _remember(self, rec: Record, *, final: bool = True) -> None:
        """Store the record. `final=False` is the interim write of a streamed request (the answer is
        still being generated): it is stored, so `explain` works while the stream runs, but it does
        not reach `on_request` — otherwise `serve` would print two lines per streamed request, the
        first one with a meaningless 0.0 s. Nor is it counted in the usage statistics until it is
        finished (`done`). A request handled while the statistics are off (the setting, or no Cloud
        API Key yet) is never counted: it is marked now, so switching them on later sends nothing
        about the time before."""
        rec.done = final
        if final and not self.usage_stats_on:
            rec.stats_reported = True
        self.store.put(rec)
        if final and self.on_request is not None:
            with contextlib.suppress(Exception):      # printing must never fail a request
                self.on_request(rec)
        self._puts_since_prune += 1
        if self._puts_since_prune >= 500:
            self._prune()

    def _prune(self) -> None:
        self._puts_since_prune = 0
        days = self.settings.records_keep_days
        if days:
            self.store.prune(before=time.time() - days * 86400.0)

    def record(self, request_id: str) -> Record | None:
        return self.store.get(request_id)

    def stats(self, *, since: float | None = None, until: float | None = None) -> dict:
        """Usage and the comparison against 'always the biggest model' (records.compute_stats)."""
        return compute_stats(self.store.query(since=since, until=until), self.pool)


def new_request_id() -> str:
    return "req_" + uuid.uuid4().hex[:20]


# Contract §0: a request that sends X-Request-Id gets it back. A caller's own id is what makes its logs and
# the `explain` command line up, so it is used as the record's key — but it arrives from outside, lands in
# the records database and in the answer's `id`, so it is bounded first. Anything longer or stranger than
# this falls back to a generated id rather than being rejected: the request itself is fine.
MAX_REQUEST_ID_LEN = 128


def request_id_or_new(given: str | None) -> str:
    """The caller's id when it is a plain short token, else a fresh one."""
    rid = (given or "").strip()
    if not rid or len(rid) > MAX_REQUEST_ID_LEN:
        return new_request_id()
    if not all(0x21 <= ord(c) <= 0x7E for c in rid):      # printable ASCII, no spaces or control chars
        return new_request_id()
    return rid
