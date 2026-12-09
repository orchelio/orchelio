"""The daemon's side of contract §11: send text-free Features to the cloud, get a Plan back.

    CloudClient.route(features, pool, max_alternatives=...) → core Plan   (the `selector` of core.route)
    CloudClient.models(pool_name) / status()

Model ids on the wire are aliases (Ollama tags); this module maps mids ↔ aliases with the pool.
Failures are typed so the service can run the fallback chain (§11.6): CloudUnavailable (connection,
timeout, 5xx, bad key, rate limit), CloudQuotaExceeded (429 quota_exceeded, carries the quota), and
core.NoCandidates for the cloud's 422."""

from __future__ import annotations

import contextlib
import json
import logging
import platform
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import httpx

from orchelio.branding import package_version
from orchelio_core.pool import Pool
from orchelio_core.route import Features, NoCandidates, Plan

logger = logging.getLogger(__name__)


def when_utc(iso: str | None) -> str:
    """`YYYY-MM-DDT00:00:00Z` → `YYYY-MM-DD 00:00 UTC`. The quota period is defined on the cloud's clock
    (UTC), so it is shown as such and never converted to local time."""
    if not iso:
        return "?"
    text = iso.replace("T", " ").replace("Z", "").replace("+00:00", "")
    return f"{text[:16]} UTC" if len(text) >= 16 else f"{text} UTC"


def quota_line(quota: dict | None) -> str:
    """`this period 1,234/10,000 calls, resets YYYY-MM-DD 00:00 UTC` (the same words in status and login)."""
    q = quota or {}
    return (f"this period {q.get('used', 0):,}/{q.get('limit', 0):,} calls, "
            f"resets {when_utc(q.get('resets_at'))}")


class CloudUnavailable(Exception):
    def __init__(self, reason: str, message: str = ""):
        super().__init__(message or reason)
        # connect | timeout | http_5xx | unauthorized | key_revoked | rate_limited | bad_response | ...
        self.reason = reason
        self.message = message or reason


class CloudQuotaExceeded(CloudUnavailable):
    def __init__(self, quota: dict | None, message: str = "", billing: dict | None = None):
        super().__init__("quota_exceeded", message)
        self.quota = quota or {}
        self.billing = billing          # §11.3 `billing`, when the cloud sent it


BILLING_STATES = ("free", "paid", "empty")
WHEN_EMPTY = ("cheapest", "biggest", "reject")


def usd(micro) -> str:
    """`$4.9995` for 4,999,500 millionths of a dollar and `$5` for 5,000,000: up to four decimals (one
    request is $0.0005), no zeros at the end — the same way the web and the cloud's mails write it."""
    return "$" + f"{int(micro or 0) / 1_000_000:,.4f}".rstrip("0").rstrip(".")


class PlanCache:
    """The cloud's decisions by request shape (§11.6 key), kept on disk (contract §11.6).

    A decision stays usable while three things hold: the table version it was made under is still the
    cloud's, the monitor's update number is still the cloud's, and the key's lease has not run out.
    `set_current(...)` tells the cache what the cloud's current values are (from a plan or from the
    status poll); `get(fresh=True)` answers only with entries that match them (or, when the cloud
    sends a ttl, within that ttl). `fresh=False` is the outage fallback: a version-stale entry
    beats no decision at all. Bounded, oldest-first eviction; written to `path` after each change so
    a restart starts warm — that is the point: the second request of a shape never waits for the
    cloud again, online or offline.
    """

    # A file in another format (its keys have another length) is dropped rather than migrated — the
    # entries are a cache, and re-asking the cloud is cheap.
    FORMAT = 2

    def __init__(self, max_entries: int = 5000, path: Path | None = None):
        self.max_entries = max_entries
        self.path = Path(path) if path else None
        self._entries: dict[tuple, dict] = {}
        self._lock = threading.Lock()
        self.version: str | None = None          # the cloud's current table version (for our pool)
        self.update_no: int | None = None        # the cloud's current monitor number
        self.lease_until: float | None = None    # epoch seconds; None = no lease known
        if self.path is not None:
            self.load()

    @staticmethod
    def key(features: Features, *, loaded: set[str], conf_supported: bool) -> tuple:
        """Everything the cloud's answer depends on. A field that changes the decision and is not
        here would be answered from the wrong cached plan, silently. `streaming` is part of it: it
        switches the speed axis from completion time to what a reader feels, so the same shape
        streamed and not streamed are two different decisions."""
        p = features.priority
        return (features.category, features.format,
                (int(p.get("quality", 0)), int(p.get("cost", 0)), int(p.get("speed", 0))),
                frozenset(features.candidates), frozenset(loaded), bool(features.tests_available),
                bool(conf_supported), bool(getattr(features, "streaming", False)))

    # ── what the cloud says is current ──
    def set_current(self, version: str | None, update_no: int | None, lease_until: str | None) -> None:
        with self._lock:
            if version is not None:
                self.version = version
            if update_no is not None:
                self.update_no = int(update_no)
            if lease_until:
                with contextlib.suppress(ValueError):
                    self.lease_until = datetime.fromisoformat(lease_until.replace("Z", "+00:00")).timestamp()
        self.save()

    def _fresh(self, e: dict, now: float) -> bool:
        if now < e["expires"]:                       # a cloud that hands out a ttl
            return True
        if e.get("version") is None or self.version is None:
            return False
        if e["version"] != self.version or e.get("update_no") != self.update_no:
            return False
        return self.lease_until is None or now < self.lease_until

    def put(self, key: tuple, plan: Plan, *, ttl_s: float, now: float) -> None:
        with self._lock:
            if key not in self._entries and len(self._entries) >= self.max_entries:
                del self._entries[next(iter(self._entries))]
            self._entries[key] = {"plan": plan, "expires": now + max(0.0, ttl_s), "stored": now,
                                  "version": plan.pool_version, "update_no": plan.monitor_update_no}
        self.save()

    def get(self, key: tuple, *, now: float, fresh: bool) -> Plan | None:
        with self._lock:
            e = self._entries.get(key)
            if e is None:
                return None
            if fresh and not self._fresh(e, now):
                return None
            return e["plan"]

    def usable(self, now: float | None = None) -> int:
        """How many entries would answer right now without the cloud."""
        now = time.time() if now is None else now
        with self._lock:
            return sum(1 for e in self._entries.values() if self._fresh(e, now))

    def __len__(self) -> int:
        return len(self._entries)

    # ── the file ──
    @staticmethod
    def _key_to_json(key: tuple) -> list:
        cat, fmt, pri, cands, loaded, tests, conf, streaming = key
        return [cat, fmt, list(pri), sorted(cands), sorted(loaded), tests, conf, streaming]

    @staticmethod
    def _key_from_json(k: list) -> tuple:
        cat, fmt, pri, cands, loaded, tests, conf, streaming = k
        return (cat, fmt, tuple(pri), frozenset(cands), frozenset(loaded), bool(tests), bool(conf),
                bool(streaming))

    def save(self) -> None:
        if self.path is None:
            return
        with self._lock:
            body = {"format": self.FORMAT, "version": self.version, "update_no": self.update_no,
                    "lease_until": self.lease_until,
                    "entries": [{"key": self._key_to_json(k), "plan": asdict(e["plan"]),
                                 "expires": e["expires"], "stored": e["stored"],
                                 "version": e.get("version"), "update_no": e.get("update_no")}
                                for k, e in self._entries.items()]}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(body), encoding="utf-8")
            tmp.replace(self.path)
        except OSError as e:          # a read-only config dir: the cache simply stays in memory
            logger.warning("plan cache not written to %s: %s", self.path, e)

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            body = json.loads(self.path.read_text(encoding="utf-8"))
            if body.get("format") != self.FORMAT:
                return
            entries = {}
            for row in body.get("entries", []):
                entries[self._key_from_json(row["key"])] = {
                    "plan": Plan(**row["plan"]), "expires": float(row.get("expires") or 0.0),
                    "stored": float(row.get("stored") or 0.0), "version": row.get("version"),
                    "update_no": row.get("update_no")}
        except (OSError, ValueError, TypeError, KeyError) as e:
            logger.warning("plan cache at %s ignored: %s", self.path, e)
            return
        with self._lock:
            self._entries = entries
            self.version, self.update_no = body.get("version"), body.get("update_no")
            self.lease_until = body.get("lease_until")


KEEPALIVE_S = 300.0      # idle connection to the cloud kept this long (nginx: keepalive_timeout 300s)


class CloudClient:
    def __init__(self, url: str, key: str | None, *, pool_name: str, timeout_s: float = 2.0,
                 transport: httpx.BaseTransport | None = None):
        self.url = url.rstrip("/")
        self.key = key
        self.pool_name = pool_name
        self.timeout_s = timeout_s
        # Keep the connection to the cloud open between requests. httpx drops an idle connection after
        # 5 s by default, so a user who reads the answer before the next question would pay the TLS
        # handshake again every time (measured across the Pacific: 533 ms on a fresh connection, 175 ms
        # on a live one). The cloud keeps its side open for the same KEEPALIVE_S.
        self._client = httpx.Client(base_url=self.url, timeout=httpx.Timeout(timeout_s),
                                    transport=transport,
                                    limits=httpx.Limits(keepalive_expiry=KEEPALIVE_S))
        self._lock = threading.Lock()
        self.counts = {"cloud": 0, "unavailable": 0, "quota_exceeded": 0}
        self.last_error: str | None = None
        self.last_quota: dict | None = None
        self.lease_until: str | None = None
        # §11.3 `billing` as last heard from the cloud, plus `resets_at` (the end of the period it was
        # said in). None = never heard, or the cloud did not say. `on_billing` is called when it
        # changes, so the service can keep it across restarts.
        self.billing: dict | None = None
        self.on_billing = None
        self.daemon = {"version": package_version(),
                       "os": f"{platform.system().lower()}-{platform.machine()}"}

    # ── request / response mapping ──
    def build_request(self, features: Features, pool: Pool, *, max_alternatives: int, loaded: set[str],
                      conf_supported: bool) -> dict:
        f = features
        speed = {}
        for mid in f.candidates:
            # Only local LLMs (§11.2): a commercial LLM's speed is the provider's, the same for every
            # user, and the cloud measures it in one place. What this machine can measure is its own.
            if ((pool.meta_by_mid.get(mid) or {}).get("provider") or "ollama") != "ollama":
                continue
            rates = pool.speed_by_name.get(pool.name_of(mid)) or {}
            if rates.get("sec_per_in_token") is None or rates.get("sec_per_out_token") is None:
                continue
            row = {"sec_per_in_token": rates["sec_per_in_token"],
                   "sec_per_out_token": rates["sec_per_out_token"],
                   "reload_s": float(rates.get("reload_s") or 0.0)}
            if rates.get("ttft_ms") is not None:
                # This machine's calibration measured the time to the first visible
                # character, and how long the prompt was when it did. The cloud needs both to weigh a
                # streamed request (§11.2 `speed.ttft_ms`); a commercial row gets its own from the
                # cloud's LLM Monitor, so only the local rows carry these.
                row["ttft_ms"] = float(rates["ttft_ms"])
                if rates.get("ttft_in_tokens") is not None:
                    row["ttft_in_tokens"] = float(rates["ttft_in_tokens"])
            speed[pool.alias_of(mid)] = row
        # rules.models (§7): declared models are candidates with the user's quality; the cloud merges
        # them into the table for this request (§11.2 `declared`). A commercial declaration also sends
        # its vendor and price, without which the cloud could not weigh its cost.
        declared = []
        for m in f.candidates:
            meta = pool.meta_by_mid.get(m, {})
            if not meta.get("declared"):
                continue
            row = {"id": pool.alias_of(m), "quality": meta.get("quality")}
            provider = str(meta.get("provider") or "ollama")
            if provider != "ollama":
                row["provider"] = provider
                row["price"] = {"input": float(meta.get("cost_input") or 0.0),
                                "output": float(meta.get("cost_output") or 0.0)}
            if meta.get("context_window"):
                row["context_window"] = int(meta["context_window"])
            declared.append(row)
        return {
            "category": f.category, "format": f.format, "in_tokens": int(f.input_tokens),
            "priority": {"quality": int(f.priority.get("quality", 0)), "cost": int(f.priority.get("cost", 0)),
                         "speed": int(f.priority.get("speed", 0))},
            "pool": self.pool_name,
            "candidates": [pool.alias_of(m) for m in f.candidates],
            "declared": declared,
            "loaded": sorted(a for a in loaded if pool.mid_of_alias(a)),
            "speed": speed,
            "tests_available": bool(f.tests_available),
            "conf_supported": bool(conf_supported),
            "streaming": bool(getattr(f, "streaming", False)),
            "max_alternatives": int(max_alternatives),
            "daemon": self.daemon,
        }

    @staticmethod
    def to_plan(body: dict, features: Features, pool: Pool) -> Plan:
        f = features

        def mid(alias: str | None) -> str | None:
            if alias is None:
                return None
            m = pool.mid_of_alias(alias)
            if m is None:
                raise CloudUnavailable("bad_response", f"cloud answered with unknown model {alias!r}")
            return m

        p = body["plan"]
        steps = [mid(a) for a in p["steps"]]
        single = mid(body.get("single")) or steps[0]
        prefix = (f"static rule #{f.matched_rule + 1} → dynamic; " if f.matched_rule is not None else "") + \
                 (f"no classifier installed, assuming {f.category}; " if f.category_assumed else "")
        return Plan(kind=p["kind"], steps=steps, escalation=mid(p.get("escalation")),
                    stop_rule=p.get("stop_rule"), theta=p.get("theta"), single=single,
                    alternatives=[m for m in (mid(a) for a in body.get("alternatives", [])) if m],
                    category=f.category, format=f.format, input_tokens=int(f.input_tokens),
                    matched_rule=f.matched_rule, rationale=prefix + str(body.get("rationale", "")),
                    plan_source="cloud", estimates=body.get("estimates"), gate=p.get("gate"),
                    plan_token=body.get("plan_token"), pool_version=body.get("pool_version"),
                    monitor_update_no=body.get("monitor_update_no"))

    # ── HTTP ──
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.key}"} if self.key else {}

    def _call(self, method: str, path: str, json: dict | None = None) -> dict:
        try:
            r = self._client.request(method, path, json=json, headers=self._headers())
        except httpx.TimeoutException as e:
            raise CloudUnavailable("timeout", f"cloud did not answer within {self.timeout_s:g} s") from e
        except httpx.HTTPError as e:
            raise CloudUnavailable("connect", f"cannot reach the cloud at {self.url}: {e}") from e
        if r.status_code < 300:
            return r.json()
        try:
            err = r.json().get("error") or {}
        except ValueError:
            err = {}
        code = err.get("code") or f"http_{r.status_code}"
        message = err.get("message") or r.text[:200]
        if r.status_code == 422 and code == "no_candidates":
            raise NoCandidates(message)
        if r.status_code == 429 and code == "quota_exceeded":
            details = err.get("details") or {}
            raise CloudQuotaExceeded(details.get("quota"), message, details.get("billing"))
        if r.status_code >= 500:
            raise CloudUnavailable(f"http_{r.status_code}", message)
        raise CloudUnavailable(code, message)     # 400 / 401 / 403 / 404 / 429 rate_limited

    def route(self, features: Features, pool: Pool, *, max_alternatives: int = 3,
              loaded: set[str] = frozenset(), conf_supported: bool = False) -> Plan:
        body = self.build_request(features, pool, max_alternatives=max_alternatives, loaded=loaded,
                                  conf_supported=conf_supported)
        try:
            resp = self._call("POST", "/cloud/v1/route", body)
        except CloudQuotaExceeded as e:
            self._note("quota_exceeded", e.message, e.quota)
            # a cloud that does not send `billing` yet: the answer itself says the balance cannot pay,
            # and the choice it would have named is the default one
            self.note_billing(e.billing or {"state": "empty", "when_empty": "cheapest"}, e.quota)
            raise
        except CloudUnavailable as e:
            self._note("unavailable", e.message, None)
            raise
        try:
            plan = self.to_plan(resp, features, pool)
        except (KeyError, TypeError) as e:
            self._note("unavailable", f"malformed cloud response: {e}", None)
            raise CloudUnavailable("bad_response", f"malformed cloud response: {e}") from e
        with self._lock:
            self.counts["cloud"] += 1
            self.last_quota = resp.get("quota")
        plan.ttl_s = float(resp.get("ttl_s") or 0.0)
        self.lease_until = resp.get("lease_until")       # §11.3
        self.note_billing(resp.get("billing"), resp.get("quota"))
        return plan

    # ── billing (§11.3) ──
    def note_billing(self, billing: dict | None, quota: dict | None) -> None:
        """Keep what the cloud just said about paying. Anything that is not a known state reads as
        "not said" (None), and then the next request simply asks the cloud."""
        new = None
        if isinstance(billing, dict) and billing.get("state") in BILLING_STATES:
            choice = billing.get("when_empty")
            new = {"state": billing["state"], "when_empty": choice if choice in WHEN_EMPTY else "cheapest",
                   "balance_micro": int(billing.get("balance_micro") or 0),
                   "price_micro": int(billing.get("price_micro") or 0),
                   "resets_at": (quota or {}).get("resets_at")}
        with self._lock:
            changed = new != self.billing
            self.billing = new
        if changed and self.on_billing is not None:
            self.on_billing(new)

    def balance_empty(self, now: float | None = None) -> dict | None:
        """The billing as last heard, when it says: the free requests are used and the balance cannot
        pay. None otherwise — also once the period it was said in has ended (the free requests are
        back, so the cloud is asked again), and when nothing was ever heard."""
        b = self.billing
        if not b or b.get("state") != "empty":
            return None
        resets = b.get("resets_at")
        if resets:
            try:
                end = datetime.fromisoformat(str(resets).replace("Z", "+00:00")).timestamp()
            except ValueError:
                end = None
            if end is not None and (time.time() if now is None else now) >= end:
                return None
        return b

    def models(self, pool_name: str | None = None, *, installed: list[str] | None = None) -> dict:
        """The table's model list (§11.4); with `installed`, also the cloud's "worth adding" suggestions."""
        path = f"/cloud/v1/pools/{pool_name or self.pool_name}/models"
        if installed:
            path += "?installed=" + ",".join(installed)
        return self._call("GET", path)

    def status(self) -> dict:
        resp = self._call("GET", "/cloud/v1/status")
        self.note_billing(resp.get("billing"), resp.get("quota"))
        return resp

    def report_usage(self, body: dict) -> dict:
        """§11.8: one batched usage report. The answer carries the quota after counting and the
        extended lease; both are kept for `status`."""
        resp = self._call("POST", "/cloud/v1/usage", body)
        with self._lock:
            if resp.get("quota"):
                self.last_quota = resp["quota"]
            if resp.get("lease_until"):
                self.lease_until = resp["lease_until"]
        if resp.get("billing"):
            self.note_billing(resp["billing"], resp.get("quota"))
        return resp

    def report_stats(self, body: dict) -> dict:
        """§11.10: one usage-statistics report (sums by day; usage_stats.py defines what is in it)."""
        return self._call("POST", "/cloud/v1/stats", body)

    def _note(self, kind: str, message: str, quota: dict | None) -> None:
        with self._lock:
            self.counts[kind] += 1
            self.last_error = message
            if quota:
                self.last_quota = quota
        logger.warning("cloud %s: %s", kind, message)

    def close(self) -> None:
        self._client.close()
