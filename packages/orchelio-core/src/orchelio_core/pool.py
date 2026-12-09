"""One entry point for "what the measured DB knows".

A `Pool` bundles: model metadata (name, alias, cost proxies, policy), per-(category × format) accuracy
statistics, composite-candidate statistics (cascade / gates / votes), the speed table, expected output
lengths, and confidence-gate specs. Nothing here decides anything.

`load_pool` here builds the *light* pool the daemon runs with: the model list and the speed tables. The
statistics (`category_best_lookup`, `conf_gate_*`) are read only where the selection runs — the cloud;
the fields exist on `Pool` so that one type serves both.

File formats are shared with the evaluator so the same artifacts serve both.
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

SPEED_KEYS = ("latency_ms", "chars_per_sec", "sec_per_in_token", "sec_per_out_token",
              "chars_per_out_token", "decode_tps", "prefill_tps",
              "cold_load_ms",    # written by the daemon's `calibrate`; absent (None) in the shipped tables
              "overhead_ms",     # the per-request constant c of a commercial API (network + queue),
                                 # fitted from usage logs; empty for local models, whose
                                 # calibration folds the fixed cost into sec_per_in_token
              "ttft_ms",         # measured time to the first visible character
                                 # (thinking included, since thinking is silent). The speed axis of a
                                 # streamed request is what the reader feels, and that wait ends here;
                                 # `utility.felt_time_sec` prices the rest at FELT_STREAM_WEIGHT.
                                 # Local rows carry it in the CSV (`ttft_ms_p50`, written by the daemon's
                                 # calibration); commercial rows get it per request from the cloud's LLM
                                 # Monitor. Empty → the completion time is used
              "ttft_in_tokens")  # how long the prompt was when ttft_ms was measured, so that a request
                                 # with a different input length can be priced (utility.ttft_sec).
                                 # Empty → the measured value is used as it stands

# A couple of SPEED_KEYS are written under another name by the measuring side. The CSV keeps the name the
# measurement gave them (`ttft_ms_p50` is a median over the calibration's requests); the table uses the
# shorter name, because what the selection needs is "the time to the first character", however it was
# summarised.
SPEED_COLUMN_ALIASES = {"ttft_ms": ("ttft_ms", "ttft_ms_p50")}


def safe_mid(name: str) -> str:
    """HF-style name → the model id used in the measured DB (last path component)."""
    return str(name).split("/")[-1].strip()


COST_UNIT_RELATIVE = "relative_param_pct"   # compute proxy: model size x 1% (local models)
COST_UNIT_USD = "usd_per_mtok"              # real price per million tokens (commercial APIs)


def model_meta_from_list(model_list: list[dict]) -> dict:
    """model_list rows → {mid: {...}}.

    The commercial fields are carried through: without them a $0.10/Mtok price cannot be told from a
    compute proxy, nor which vendor serves a model. Defaults: a row with no `provider` is a local Ollama
    model priced in compute proxies with logprobs available.
    """
    out: dict[str, dict] = {}
    for m in model_list:
        mid = f"{m['name']}_{m.get('reason_effort', '')}" if m.get("reason_effort") else m["name"]
        out[safe_mid(mid)] = {
            "name": m["name"], "alias": m.get("alias", m["name"]),
            "cost_input": float(m.get("cost_input", 0.0)),
            "cost_output": float(m.get("cost_output", 0.0)),
            "max_wq": (float(m["max_wq"]) if m.get("max_wq") is not None else None),
            "family": m.get("family"),         # informational (model list on the wire, §11.4)
            # --- commercial API support ---
            "provider": m.get("provider") or "ollama",       # which backend serves it
            "backend": m.get("backend"),                     # responses / openai_compat / messages
            "base_url": m.get("base_url"),                   # openai_compat only (xAI vs Gemini differ)
            "cost_unit": m.get("cost_unit") or COST_UNIT_RELATIVE,
            "price_tiers": m.get("price_tiers"),             # price steps by input length
            "price_until": m.get("price_until"),             # end date of an introductory price
            "price_next": m.get("price_next"),
            "context_window": m.get("context_window"),
            "logprobs": bool(m.get("logprobs", True)),       # commercial: all four are False
            "decoding": m.get("decoding"),                   # settings a routed request reproduces (§3)
            "rpm": m.get("rpm"),
            "concurrency": m.get("concurrency"),
            "attribution": m.get("attribution"),             # vendor fields that declare our purpose
            "stream_usage": m.get("stream_usage"),           # vendor accepts stream_options.include_usage
            "min_plan": m.get("min_plan"),                   # lowest plan that may use it (cloud fills it)
            "routing": m.get("routing") is not False,        # False: usable by name, never chosen (below)
        }
    return out


def routable(meta: dict | None) -> bool:
    """May AI Routing choose this model?

    A row with `"routing": false` is listed, priced and reachable — a request that names it, or a rule
    that sends requests to it, is answered by it — but nothing chooses it on its own: it is not a
    candidate of the dynamic selection, not a runner-up, not the cheapest-model default, and not the
    "always the biggest model" baseline. A row without the field (and a model outside the pool) is
    routable."""
    return (meta or {}).get("routing") is not False


def routable_mids(pool: Pool, mids) -> list[str]:
    """`mids` without the models AI Routing may not choose (order kept)."""
    return [m for m in mids if routable(pool.meta_by_mid.get(m))]


def load_speed_table(path: Path) -> dict:
    """speed_latest.csv → {HF name: {latency_ms, chars_per_sec, sec_per_in_token, ...}} (SPEED_KEYS)."""
    path = Path(path)
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            out[str(r["model"])] = {k: _speed_value(r, k) for k in SPEED_KEYS}
    return out


def _speed_value(row: dict, key: str) -> float | None:
    for col in SPEED_COLUMN_ALIASES.get(key, (key,)):
        v = row.get(col)
        if v not in (None, ""):
            return float(v)
    return None


def load_out_tokens_by_task(path: Path) -> dict:
    """speed_by_task_latest.csv → {(HF name, task): out_tokens_p50}"""
    path = Path(path)
    if not path.exists():
        return {}
    out: dict[tuple[str, str], float] = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            v = r.get("out_tokens_p50")
            if v not in (None, ""):
                out[(str(r["model"]), str(r["task"]))] = float(v)
    return out


@dataclass
class Pool:
    """Everything the router needs about the measured model pool. Plain dicts inside, for `utility.py`."""

    meta_by_mid: dict                       # mid → {name, alias, cost_input, cost_output, max_wq}
    stats: dict                             # category → mid → {accuracy (%), count}
    stats_by_format: dict = field(default_factory=dict)   # category → fmt → mid → {accuracy, count}
    table: dict = field(default_factory=dict)              # category → best mid (Category-Best)
    top_n: dict = field(default_factory=dict)              # category → [mid, ...] by pool accuracy
    cascade: dict = field(default_factory=dict)            # {"CODE": {...}} incl. "seq"
    gates: dict = field(default_factory=dict)              # category → fmt → [gate spec]
    votes: dict = field(default_factory=dict)              # category → fmt → vote spec
    speed_by_name: dict = field(default_factory=dict)      # HF name → rates
    out_tok_by_task: dict = field(default_factory=dict)    # (HF name, task) → tokens
    conf_gates: dict = field(default_factory=dict)         # category → [conf gate spec]
    version: str = "unknown"

    @property
    def model_ids(self) -> list[str]:
        return list(self.meta_by_mid)

    def name_of(self, mid: str) -> str:
        """HF-style name; a mid outside the pool (user-declared model) is its own name."""
        m = self.meta_by_mid.get(mid)
        return m["name"] if m else mid

    def alias_of(self, mid: str) -> str:
        """Backend name; a mid outside the pool (user-declared model) is its own alias."""
        m = self.meta_by_mid.get(mid)
        return m["alias"] if m else mid

    def mid_of_alias(self, alias: str) -> str | None:
        for mid, m in self.meta_by_mid.items():
            if m["alias"] == alias:
                return mid
        return None

    def restricted(self, installed_mids: list[str] | None) -> Pool:
        """A view limited to installed models (meta only; statistics stay intact so the selection drops
        a composite candidate whose members are missing)."""
        if installed_mids is None:
            return self
        keep = {m for m in installed_mids if m in self.meta_by_mid}
        return Pool(
            meta_by_mid={m: v for m, v in self.meta_by_mid.items() if m in keep},
            stats=self.stats, stats_by_format=self.stats_by_format, table=self.table, top_n=self.top_n,
            cascade=self.cascade, gates=self.gates, votes=self.votes, speed_by_name=self.speed_by_name,
            out_tok_by_task=self.out_tok_by_task, conf_gates=self.conf_gates, version=self.version,
        )


def load_pool(*, models_json: Path | None = None, model_list: list[dict] | None = None,
              speed_csv: Path, speed_by_task_csv: Path, version: str | None = None) -> Pool:
    """The daemon's *light* pool: the model list and the speed tables, no statistics (the cloud has
    those). Give either `models_json` (product) or `model_list`."""
    if model_list is None:
        if models_json is None:
            raise ValueError("models_json or model_list is required")
        with Path(models_json).open() as f:
            model_list = json.load(f)["models"]
    return Pool(
        meta_by_mid=model_meta_from_list(model_list),
        stats={},
        speed_by_name=load_speed_table(speed_csv),
        out_tok_by_task=load_out_tokens_by_task(speed_by_task_csv),
        version=version or "unknown",
    )


def write_models_json(path: Path, *, version: str, models: list[dict]) -> None:
    """The daemon's cache of the cloud's model list (contract §11.4), in the models.json shape."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        json.dump({"version": version, "models": models}, f, indent=1)
    tmp.replace(path)
