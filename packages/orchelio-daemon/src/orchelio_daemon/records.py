"""Request records: the SQLite store behind `explain` and `stats`.

One row per request. What is kept is what the daemon decided and what happened (models called, timings,
tokens, decisions, errors) — never the prompt or the completion text. With `path=None`
the store is in memory (tests, or no config dir), which behaves the same but does not survive a restart.

`compute_stats` turns a range of rows into the user-facing numbers: usage by model / plan /
priority, router latency, failovers and trips, and the comparison against "always the biggest model"
in compute (the pool's cost proxy), time (the measured speed table) and expected accuracy (the measured DB).
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields

from orchelio_core import utility
from orchelio_core.pool import Pool, routable

SCHEMA_VERSION = 1
JSON_FIELDS = ("priority", "alternatives", "calls", "trace", "estimates")

_SINCE = re.compile(r"^(\d+)([mhdw])$")


def parse_since(text: str | None) -> float | None:
    """'10m' / '24h' / '7d' / '2w' → epoch seconds; 'all' / None → None (`<cmd> stats --since`,
    `GET /v1/stats?since=`). Raises ValueError for anything else."""
    if not text or text == "all":
        return None
    m = _SINCE.match(text)
    if not m:
        raise ValueError("use e.g. 10m, 24h, 7d, 2w or all")
    n, unit = int(m.group(1)), m.group(2)
    return time.time() - n * {"m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}[unit]


@dataclass
class Record:
    """What happened for one request (the source of `explain`). No prompt text is stored."""

    request_id: str
    created: float
    priority: dict
    routed: bool
    plan_kind: str | None = None
    category: str | None = None
    format: str | None = None
    input_tokens: int = 0
    chosen: str | None = None                 # mid that answered
    alias: str | None = None
    single: str | None = None
    alternatives: list[str] = field(default_factory=list)
    matched_rule: int | None = None
    rationale: str = ""
    decision: str = ""
    calls: list[dict] = field(default_factory=list)
    trace: list[str] = field(default_factory=list)
    router_ms: float = 0.0
    total_ms: float = 0.0
    error: str | None = None
    classify_ms: float = 0.0                  # part of router_ms spent in the category classifier
    # Where the plan came from (local | cloud | cache | static | default), why the cloud did not
    # answer, and the cloud's {chosen, baseline} estimates (contract §11.3 / §11.6)
    plan_source: str = ""
    fallback_reason: str | None = None
    estimates: dict | None = None
    # contract §11.8: the cloud's token for the decision used, and whether this request has
    # been counted in a usage report (only `cache`-sourced requests are reported; `cloud` ones were
    # counted by the cloud when it answered)
    plan_token: str | None = None
    reported: bool = False
    # contract §11.10 (usage statistics): the kind of client that sent the request (a name from
    # usage_stats.CLIENTS, never the User-Agent itself), whether the answer was streamed, the time to
    # its first visible character, whether the request is finished (False while a stream still runs)
    # and whether a statistics report has counted it (also True for a request handled while the
    # statistics were off: it is never reported)
    client: str = ""
    streamed: bool = False
    ttft_ms: float | None = None
    done: bool = True
    stats_reported: bool = False

    def line(self, pool: Pool) -> str:
        """One line for the terminal running `serve` and for the `tail` command:

            12:03:41  CODE/code  q4c3s3  → qwen2.5-coder:3b  cloud  1.2s

        Someone using a tool (Continue, Open WebUI) sees only the answer, so nothing else tells
        them which LLM replied — the response's `model` field is there, but the tools do not show
        it, and `explain` needs a request id they never see.
        """
        when = time.strftime("%H:%M:%S", time.localtime(self.created))
        where = f"{self.category}/{self.format}" if self.category else ("pass-through" if not self.routed
                                                                        else "-")
        p = self.priority or {}
        pri = (f"q{p.get('quality')}c{p.get('cost')}s{p.get('speed')}" if self.routed and p else "")
        who = self.alias or (pool.alias_of(self.chosen) if self.chosen else "?")
        kind = "" if self.plan_kind in (None, "single") else f" [{self.plan_kind}]"
        src = self.plan_source or ("passthrough" if not self.routed else "local")
        secs = f"{(self.total_ms or 0.0) / 1000:.1f}s"
        err = f"  ERROR {self.error}" if self.error else ""
        return f"{when}  {where:14s} {pri:9s} → {who}{kind}  {src}  {secs}{err}"

    def summary(self, pool: Pool) -> str:
        parts: list[str] = []
        if not self.routed:
            # name what did *not* happen, so a forgotten reserved model id is obvious here too
            parts.append(f"Pass-through to {self.alias}: the request named this model, so there was no "
                         f"classification and no selection.")
        else:
            p = self.priority
            pri = f"priority q={p.get('quality')} c={p.get('cost')} s={p.get('speed')}."
            if self.category:
                verb = "Treated as" if "no classifier installed" in self.rationale else "Classified as"
                parts.append(f"{verb} {self.category}/{self.format}; {pri}")
            else:   # a static rule decided before the classifier was needed
                parts.append(f"Format {self.format or '?'}; classifier not consulted; {pri}")
            parts.append(self.rationale.rstrip(".") + "." if self.rationale else "")
            if self.plan_source and self.plan_source != "local":
                why = f" ({self.fallback_reason})" if self.fallback_reason else ""
                parts.append(f"Plan from {self.plan_source}{why}.")
            if self.decision:
                parts.append(f"Execution: {self.decision}.")
            if self.calls:
                names = ", ".join(
                    f"{c['alias']} ({c['ms']:.0f} ms{', ' + c['note'] if c.get('note') else ''})"
                    for c in self.calls)
                parts.append(f"Models called: {names}.")
            if self.alias:
                parts.append(f"Answered by {self.alias}." if self.calls
                             else f"Recommended {self.alias} (not run).")
        select_ms = max(0.0, self.router_ms - self.classify_ms)
        split = (f" (classify {self.classify_ms:.0f}, select {select_ms:.0f})"
                 if self.routed and self.classify_ms else "")
        parts.append(f"Router time {self.router_ms:.0f} ms{split}, total {self.total_ms:.0f} ms.")
        if self.error:
            parts.append(f"Error: {self.error}")
        return " ".join(s for s in parts if s)

    @property
    def prompt_tokens(self) -> int:
        return sum(int(c.get("prompt_tokens") or 0) for c in self.calls)

    @property
    def completion_tokens(self) -> int:
        return sum(int(c.get("completion_tokens") or 0) for c in self.calls)


_COLUMNS = [f.name for f in fields(Record)]
_DDL = f"""
CREATE TABLE IF NOT EXISTS requests (
    request_id TEXT PRIMARY KEY,
    created REAL NOT NULL,
    priority TEXT NOT NULL,
    routed INTEGER NOT NULL,
    plan_kind TEXT, category TEXT, format TEXT,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    chosen TEXT, alias TEXT, single TEXT,
    alternatives TEXT NOT NULL DEFAULT '[]',
    matched_rule INTEGER,
    rationale TEXT NOT NULL DEFAULT '',
    decision TEXT NOT NULL DEFAULT '',
    calls TEXT NOT NULL DEFAULT '[]',
    trace TEXT NOT NULL DEFAULT '[]',
    router_ms REAL NOT NULL DEFAULT 0,
    total_ms REAL NOT NULL DEFAULT 0,
    error TEXT,
    classify_ms REAL NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS requests_created ON requests (created);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', '{SCHEMA_VERSION}');
"""


class RecordStore:
    """Thread-safe SQLite store. `path=None` → in memory."""

    def __init__(self, path=None, *, keep_days: float | None = None):
        self.path = str(path) if path is not None else ":memory:"
        self.keep_days = keep_days
        self._lock = threading.Lock()
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            if path is not None:
                self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(_DDL)
            self._migrate()
            self._db.commit()

    # columns that are not in the CREATE TABLE above; a database without them gets them on open
    _ADDED_COLUMNS = {"classify_ms": "REAL NOT NULL DEFAULT 0",
                      "plan_source": "TEXT NOT NULL DEFAULT ''",
                      "fallback_reason": "TEXT",
                      "estimates": "TEXT NOT NULL DEFAULT 'null'",
                      "plan_token": "TEXT",
                      "reported": "INTEGER NOT NULL DEFAULT 0",
                      "client": "TEXT NOT NULL DEFAULT ''",
                      "streamed": "INTEGER NOT NULL DEFAULT 0",
                      "ttft_ms": "REAL",
                      "done": "INTEGER NOT NULL DEFAULT 1",
                      "stats_reported": "INTEGER NOT NULL DEFAULT 0"}
    _BOOL_FIELDS = ("routed", "reported", "streamed", "done", "stats_reported")

    def _migrate(self) -> None:
        have = {r[1] for r in self._db.execute("PRAGMA table_info(requests)").fetchall()}
        for col, decl in self._ADDED_COLUMNS.items():
            if col not in have:
                self._db.execute(f"ALTER TABLE requests ADD COLUMN {col} {decl}")

    # ── write ──
    def put(self, rec: Record) -> None:
        d = asdict(rec)
        for k in JSON_FIELDS:
            d[k] = json.dumps(d[k])
        for k in self._BOOL_FIELDS:
            d[k] = int(d[k])
        cols = ", ".join(_COLUMNS)
        marks = ", ".join(":" + c for c in _COLUMNS)
        with self._lock:
            self._db.execute(f"INSERT OR REPLACE INTO requests ({cols}) VALUES ({marks})", d)
            self._db.commit()

    # ── usage reports (§11.8) ──
    def unreported(self, limit: int = 10_000) -> list[Record]:
        """Routed requests answered from the plan cache that no report has counted yet."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM requests WHERE reported = 0 AND routed = 1 AND error IS NULL "
                "AND plan_source = 'cache' AND plan_token IS NOT NULL ORDER BY created LIMIT ?",
                (int(limit),)).fetchall()
        return [self._to_record(r) for r in rows]

    def mark_reported(self, request_ids: list[str]) -> None:
        if not request_ids:
            return
        with self._lock:
            self._db.executemany("UPDATE requests SET reported = 1 WHERE request_id = ?",
                                 [(r,) for r in request_ids])
            self._db.commit()

    # ── usage statistics (§11.10) ──
    def unreported_stats(self, limit: int = 10_000) -> list[Record]:
        """Finished requests that no statistics report has counted yet: those that ran a model, and
        those that failed. A recommendation (`/v1/route`) ran nothing and is not counted."""
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM requests WHERE stats_reported = 0 AND done = 1 "
                "AND (error IS NOT NULL OR calls != '[]') ORDER BY created LIMIT ?",
                (int(limit),)).fetchall()
        return [self._to_record(r) for r in rows]

    def mark_stats_reported(self, request_ids: list[str]) -> None:
        if not request_ids:
            return
        with self._lock:
            self._db.executemany("UPDATE requests SET stats_reported = 1 WHERE request_id = ?",
                                 [(r,) for r in request_ids])
            self._db.commit()

    def meta_get(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def meta_set(self, key: str, value: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))
            self._db.commit()

    def prune(self, *, before: float) -> int:
        with self._lock:
            cur = self._db.execute("DELETE FROM requests WHERE created < ?", (before,))
            self._db.commit()
            return cur.rowcount

    # ── read ──
    def last(self, n: int = 1) -> list[Record]:
        """The most recent records, newest last (`explain` with no id, `tail`)."""
        with self._lock:
            rows = self._db.execute("SELECT * FROM requests ORDER BY created DESC LIMIT ?",
                                    (int(n),)).fetchall()
        return [self._to_record(r) for r in reversed(rows)]

    def get(self, request_id: str) -> Record | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM requests WHERE request_id = ?", (request_id,)).fetchone()
        return self._to_record(row) if row else None

    def query(self, *, since: float | None = None, until: float | None = None,
              limit: int | None = None) -> list[Record]:
        sql, args = "SELECT * FROM requests", []
        conds = []
        if since is not None:
            conds.append("created >= ?")
            args.append(since)
        if until is not None:
            conds.append("created < ?")
            args.append(until)
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY created DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        with self._lock:
            rows = self._db.execute(sql, args).fetchall()
        return [self._to_record(r) for r in rows]

    def count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM requests").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._db.close()

    @staticmethod
    def _to_record(row: sqlite3.Row) -> Record:
        d = dict(row)
        for k in JSON_FIELDS:
            d[k] = json.loads(d[k])
        d["routed"] = bool(d["routed"])
        d["reported"] = bool(d.get("reported", 0))
        d["streamed"] = bool(d.get("streamed", 0))
        d["done"] = bool(d.get("done", 1))
        d["stats_reported"] = bool(d.get("stats_reported", 0))
        return Record(**d)


# ── statistics (what the user gets compared with not routing) ──

def _biggest_mid(pool: Pool, mids: Iterable[str]) -> str | None:
    """The 'always use the biggest model' baseline: the costliest among `mids`; ties (two 8B models) go
    to the higher mean accuracy, then the name, so the baseline is the same on every run.

    Costs are compared through `utility.cost_pair`, which puts a local row's compute proxy and a
    commercial row's dollars on one scale. Comparing the raw `cost_output` would mix the two units, and
    in a pool with commercial models the baseline would always be a commercial one."""
    # a model AI Routing never chooses (`routing: false`) is not what "not routing" would have used
    cands = [m for m in mids if m in pool.meta_by_mid and routable(pool.meta_by_mid[m])]
    if not cands:
        return None

    def mean_acc(m):
        accs = [s[m]["accuracy"] for s in pool.stats.values() if m in s]
        return sum(accs) / len(accs) if accs else 0.0

    return max(cands, key=lambda m: (utility.cost_pair(pool.meta_by_mid[m])[1], mean_acc(m), m))


def compute_stats(records: list[Record], pool: Pool, *, baseline_mid: str | None = None) -> dict:
    routed = [r for r in records if r.routed]
    ok = [r for r in routed if r.error is None]
    executed = [r for r in ok if r.calls]            # /v1/route records recommend only: no calls, no timing
    used = Counter()
    for r in routed:
        for c in r.calls:
            used[c.get("alias") or "?"] += 1
    answered = Counter(r.alias or "?" for r in executed)
    recommended = Counter(r.alias or "?" for r in ok if not r.calls)
    plans = Counter(r.plan_kind or "?" for r in executed)
    # no category = a static rule decided before the classifier ran (explain: "classifier not consulted")
    cats = Counter(f"{r.category}/{r.format}" if r.category else f"not classified/{r.format or '?'}"
                   for r in ok)
    pris = Counter(f"q{r.priority.get('quality')}c{r.priority.get('cost')}s{r.priority.get('speed')}"
                   for r in routed)
    router_ms = sorted(r.router_ms for r in routed)
    total_ms = sorted(r.total_ms for r in executed)
    ok = executed                                     # comparisons below are over executed requests only
    failovers = sum(1 for r in ok if "failover" in r.decision or any("failed" in t for t in r.trace))
    escalated = sum(1 for r in ok if "escalated" in r.decision)
    errors = Counter((r.error or "").split(":")[0] for r in routed if r.error)
    sources = Counter((r.plan_source or "local") for r in routed if r.error is None)   # §11.6

    # baseline comparison: same tokens, run by the biggest model of the pool (or `baseline_mid`)
    base = baseline_mid or _biggest_mid(pool, {r.chosen for r in ok if r.chosen} | set(pool.meta_by_mid))
    cmp: dict = {}
    if base and ok:
        bmeta = pool.meta_by_mid[base]
        brates = pool.speed_by_name.get(bmeta["name"])
        cost_actual = cost_base = 0.0
        time_actual_s = time_base_s = 0.0
        n_time = 0
        acc_actual = acc_base = 0.0
        n_acc = 0
        for r in ok:
            in_tok = r.prompt_tokens or r.input_tokens
            out_tok = r.completion_tokens
            for c in r.calls:
                mid = pool.mid_of_alias(c.get("alias", "")) if c.get("alias") else None
                if mid and mid in pool.meta_by_mid:
                    cost_actual += utility.model_cost(int(c.get("prompt_tokens") or 0),
                                                      int(c.get("completion_tokens") or 0),
                                                      pool.meta_by_mid[mid])
            cost_base += utility.model_cost(in_tok, out_tok, bmeta)
            est = r.estimates or {}
            e_chosen, e_base = est.get("chosen") or {}, est.get("baseline") or {}
            bt = utility.model_time_sec(in_tok, out_tok, brates)
            if bt is None and e_base.get("time_s") is not None:
                bt = float(e_base["time_s"])          # the cloud's estimate when no local speed row
            if bt is not None and r.total_ms:
                time_actual_s += r.total_ms / 1000.0
                time_base_s += bt
                n_time += 1
            if e_chosen.get("acc") is not None and e_base.get("acc") is not None:
                # expected accuracy from the cloud's estimates (the tables are not on this machine)
                acc_actual += 100.0 * float(e_chosen["acc"])
                acc_base += 100.0 * float(e_base["acc"])
                n_acc += 1
            elif r.category and r.chosen:
                st = utility.resolve_stats(pool.stats, pool.stats_by_format, r.category, r.format)
                if r.chosen in st and base in st:
                    acc_actual += st[r.chosen]["accuracy"]
                    acc_base += st[base]["accuracy"]
                    n_acc += 1
        cmp = {
            "baseline": pool.alias_of(base),
            "compute_ratio": round(cost_actual / cost_base, 3) if cost_base > 0 else None,
            "time_ratio": round(time_actual_s / time_base_s, 3) if time_base_s > 0 else None,
            "time_n": n_time,
            "expected_accuracy_delta_pt": round((acc_actual - acc_base) / n_acc, 2) if n_acc else None,
            "accuracy_n": n_acc,
        }

    def _p(vals, q):
        return round(vals[min(len(vals) - 1, int(q * (len(vals) - 1)))], 1) if vals else None

    return {
        "requests": len(records),
        "routed": len(routed),
        "executed": len(executed),
        "route_only": sum(1 for r in routed if r.error is None and not r.calls),
        "passthrough": len(records) - len(routed),
        "errors": dict(errors),
        "answered_by": dict(answered.most_common()),
        "recommended": dict(recommended.most_common()),
        "models_called": dict(used.most_common()),
        "plans": dict(plans.most_common()),
        "categories": dict(cats.most_common()),
        "priorities": dict(pris.most_common()),
        "router_ms_p50": _p(router_ms, 0.5),
        "router_ms_p95": _p(router_ms, 0.95),
        "total_ms_p50": _p(total_ms, 0.5),
        "total_ms_p95": _p(total_ms, 0.95),
        "failovers": failovers,
        "escalations": escalated,
        "plan_sources": dict(sources.most_common()),
        "vs_biggest": cmp,
    }


def format_stats(s: dict, *, since_label: str = "") -> str:
    lines = [f"Requests{(' ' + since_label) if since_label else ''}: {s['requests']} "
             f"(routed {s['routed']}, pass-through {s['passthrough']}"
             + (f", recommend-only {s['route_only']}" if s.get("route_only") else "")
             + (f", errors {sum(s['errors'].values())}" if s["errors"] else "") + ")"]
    if s["routed"] == 0:
        return "\n".join(lines)

    def table(title, d, total):
        if not d:
            return
        lines.append(title)
        for k, v in d.items():
            lines.append(f"  {k:28s} {v:6d}  {100.0 * v / total:5.1f}%")

    n_exec = max(1, s.get("executed", s["routed"]))
    table("Answered by:", s["answered_by"], n_exec)
    table("Recommended (route only):", s.get("recommended", {}), max(1, s.get("route_only", 0)))
    table("Plans:", s["plans"], n_exec)
    table("Categories:", s["categories"], max(1, s["routed"]))
    table("Priorities:", s["priorities"], max(1, s["routed"]))
    lines.append(f"Router latency: p50 {s['router_ms_p50']} ms, p95 {s['router_ms_p95']} ms "
                 f"(target ≤ 50 ms); total p50 {s['total_ms_p50']} ms, p95 {s['total_ms_p95']} ms")
    lines.append(f"Failovers: {s['failovers']}, escalations: {s['escalations']}")
    src = s.get("plan_sources") or {}
    if src and set(src) != {"local"}:
        lines.append("Plan from: " + ", ".join(f"{k} {v}" for k, v in src.items())
                     + ("  (cache = an earlier cloud plan reused; static / default = decided locally)"
                        if any(k in src for k in ("cache", "static", "default")) else ""))
    c = s.get("vs_biggest") or {}
    if c:
        parts = []
        if c.get("compute_ratio") is not None:
            parts.append(f"compute {c['compute_ratio']:.2f}x")
        if c.get("time_ratio") is not None:
            parts.append(f"time {c['time_ratio']:.2f}x (n={c['time_n']})")
        if c.get("expected_accuracy_delta_pt") is not None:
            parts.append(f"expected accuracy {c['expected_accuracy_delta_pt']:+.1f} pt "
                         f"(n={c['accuracy_n']})")
        if parts:
            lines.append(f"vs always {c['baseline']}: " + ", ".join(parts))
    if s["errors"]:
        lines.append("Errors: " + ", ".join(f"{k} {v}" for k, v in s["errors"].items()))
    return "\n".join(lines)


def now() -> float:
    return time.time()
