"""Server settings: where the brain artifacts live, how to reach Ollama, where to listen.

Everything can be set by environment variable `<ENV_PREFIX><NAME>` (prefix from branding, e.g.
`<ENV_PREFIX>OLLAMA_URL`). Defaults point at the artifacts shipped inside the package (`data/`) and a
local Ollama; per-user files live in the app config dir (~/.config/<APP_DIR_NAME>/).

Artifacts (see orchelio_core.pool.load_pool):
  models.json                     the pool's model list (+ `version` → pool_version in /version)
  speed_latest.csv                per-model speed (the shipped one was measured on a reference machine;
                                  `calibrate` writes the user's own into config_dir, which then takes
                                  precedence)
  speed_by_task_latest.csv        expected completion length per (model, task) — always the shipped one
  dispatcher_onnx_ml12_fmt.json   the category classifier (featurizer settings + standardised linear head)
All brain files are plain JSON (no pickle, no scikit-learn at runtime). The accuracy statistics are not on
this machine: the cloud holds them and does the selection (contract §11).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from orchelio.branding import APP_DIR_NAME, DEFAULT_CLOUD_URL, ENV_PREFIX

PACKAGE_DATA = Path(__file__).parent / "data"


def _env(name: str, default: str) -> str:
    return os.environ.get(ENV_PREFIX + name, default)


def default_config_dir() -> Path:
    """Where per-user files live when `<ENV_PREFIX>CONFIG_DIR` is not set.

    `XDG_CONFIG_HOME` wins on every OS when it is set (an explicit choice). Otherwise Windows uses the
    platform's own place for per-user settings, `%APPDATA%\\<app>` (as pip, Poetry and uv do), and
    everything else `~/.config/<app>` (Docker and WSL are the Linux branch). Fixed for 1.0, because
    moving the directory later would move users' keys, rules and records.
    """
    xdg = os.environ.get("XDG_CONFIG_HOME")
    if xdg:
        return Path(xdg) / APP_DIR_NAME
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(appdata) / APP_DIR_NAME
    return Path.home() / ".config" / APP_DIR_NAME


@dataclass
class Settings:
    ollama_url: str = "http://127.0.0.1:11434"
    host: str = "127.0.0.1"
    port: int = 8765
    daemon_api_key: str | None = None            # required only when host is not loopback
    artifacts_dir: Path = PACKAGE_DATA        # models.json, the speed csvs, the dispatcher
    models_json: Path = PACKAGE_DATA / "models.json"
    config_dir: Path | None = field(default_factory=default_config_dir)   # None = no on-disk config/cache
    rules_file: Path | None = None            # None → config_dir/routing_rules.yaml if present
    cache_dir: Path | None = None             # embedding cache (None → config_dir/emb_cache)
    records_db: Path | None = None            # sqlite (None → config_dir/records.sqlite; no config dir → RAM)
    records_keep_days: float = 30.0           # pruned after this many days (0 = forever); contract §6
    keep_alive: str = "10m"
    # how long one model call may take before it counts as a failure (failover / circuit breaker).
    # 600 s suits CPU boxes where an 8B model can take minutes on a long answer.
    backend_timeout_s: float = 600.0
    test_timeout_s: float = 10.0
    # Context window sent to Ollama as options.num_ctx. Ollama's own default is 4096 regardless of the
    # model's maximum, so the guard uses min(model max, num_ctx). Raise it for long inputs (costs memory).
    num_ctx: int = 4096
    # Circuit breaker: `failure_threshold` consecutive failures leave a model out for `cooldown_s`.
    failure_threshold: int = 2
    cooldown_s: float = 120.0
    # The local models' speed is measured on this machine in the background after start (speedcal.py),
    # only while no request has been seen for `calibrate_idle_s` seconds. Off = route with the shipped
    # speed table until `calibrate` is run.
    calibrate_on_start: bool = True
    calibrate_idle_s: float = 10.0
    # Contract §11: the cloud holds the tables and does the selection. `routing`:
    #   auto   = the cloud when a cloud API key is configured, else as `local`
    #   cloud  = always ask the cloud (no key → every request falls back per §11.6)
    #   local  = never call the cloud (development: needs a selector and the tables, which are not
    #            part of this package; without them a dynamic request falls back per §11.6)
    routing: str = "auto"
    # `off` = do not load the classifier: static rules + GENERAL statistics
    classifier: str = "on"
    cloud_url: str = DEFAULT_CLOUD_URL
    cloud_api_key: str | None = None              # env, else config_dir/cloud_api_key (written by `login`)
    # The mixed pool (local + commercial) is the default, because one pool serves every user.
    # The daemon only ever offers models its backends report as available, so a user with no provider
    # API keys sees the local models alone, and a user with no Ollama sees the commercial ones alone.
    # Pinning to one side is still possible (`ollama-q4` / `commercial-api`) via ORCHELIO_CLOUD_POOL.
    cloud_pool: str = "mixed"
    cloud_timeout_s: float = 2.0              # connect + read; beyond it the fallback chain runs
    cloud_poll_s: float = 300.0               # §11.5: how often `serve` re-reads the table
                                              # version, the monitor number and the lease
    usage_report_s: float = 60.0              # §11.8: how often cached uses are reported
    # §11.10: usage statistics (sums by day; usage_stats.py is the whole definition of what is sent).
    # Sent only with a Cloud API Key; `off` sends nothing and changes nothing else.
    usage_stats: bool = True
    usage_stats_s: float = 900.0              # how often the statistics are sent
    # §11.6: while the free requests are used and the balance is empty, the daemon does not ask the
    # cloud per request; it re-reads the status this often instead, so that a top-up or a new period is
    # noticed within a minute — and within ten seconds while the account's choice is to refuse.
    empty_poll_s: float = 60.0
    reject_poll_s: float = 10.0
    request_log: bool = True                  # `serve` prints one line per request; off
                                              # replaces it with uvicorn's access log
    classify_debug: bool = False              # print the text the classifier saw, and the category it
                                              # returned, per request (to see what a tool actually
                                              # sends; off by default — it is prompt text)

    @classmethod
    def from_env(cls) -> Settings:
        s = cls()
        s.ollama_url = _env("OLLAMA_URL", s.ollama_url)
        s.host = _env("HOST", s.host)
        s.port = int(_env("PORT", str(s.port)))
        s.daemon_api_key = _env("DAEMON_API_KEY", "") or None
        s.artifacts_dir = Path(_env("ARTIFACTS_DIR", str(s.artifacts_dir)))
        s.models_json = Path(_env("MODELS_JSON", str(s.artifacts_dir / "models.json")))
        cfg = _env("CONFIG_DIR", "")
        if cfg:
            s.config_dir = Path(cfg)
        rules = _env("RULES", "")
        s.rules_file = Path(rules) if rules else None
        s.keep_alive = _env("KEEP_ALIVE", s.keep_alive)
        s.backend_timeout_s = float(_env("BACKEND_TIMEOUT_S", str(s.backend_timeout_s)))
        s.test_timeout_s = float(_env("TEST_TIMEOUT_S", str(s.test_timeout_s)))
        db = _env("RECORDS_DB", "")
        s.records_db = Path(db) if db else None
        s.records_keep_days = float(_env("RECORDS_KEEP_DAYS", str(s.records_keep_days)))
        s.num_ctx = int(_env("NUM_CTX", str(s.num_ctx)))
        s.failure_threshold = int(_env("FAILURE_THRESHOLD", str(s.failure_threshold)))
        s.cooldown_s = float(_env("COOLDOWN_S", str(s.cooldown_s)))
        s.calibrate_on_start = _env("CALIBRATE_ON_START", "on").lower() not in ("off", "0", "false", "no")
        s.calibrate_idle_s = float(_env("CALIBRATE_IDLE_S", str(s.calibrate_idle_s)))
        s.routing = _env("ROUTING", s.routing)
        s.classifier = _env("CLASSIFIER", s.classifier).lower()
        s.cloud_url = _env("CLOUD_URL", s.cloud_url).rstrip("/")
        s.cloud_api_key = _env("CLOUD_API_KEY", "") or None
        s.cloud_pool = _env("CLOUD_POOL", s.cloud_pool)
        s.cloud_timeout_s = float(_env("CLOUD_TIMEOUT_S", str(s.cloud_timeout_s)))
        s.cloud_poll_s = float(_env("CLOUD_POLL_S", str(s.cloud_poll_s)))
        s.usage_report_s = float(_env("USAGE_REPORT_S", str(s.usage_report_s)))
        s.usage_stats = _env("USAGE_STATS", "on").strip().lower() not in ("0", "off", "false", "no")
        s.usage_stats_s = float(_env("USAGE_STATS_S", str(s.usage_stats_s)))
        s.empty_poll_s = float(_env("EMPTY_POLL_S", str(s.empty_poll_s)))
        s.reject_poll_s = float(_env("REJECT_POLL_S", str(s.reject_poll_s)))
        s.request_log = _env("REQUEST_LOG", "on").strip().lower() not in ("0", "off", "false", "no")
        s.classify_debug = _env("CLASSIFY_DEBUG", "off").strip().lower() in ("1", "on", "true", "yes")
        return s

    @property
    def cloud_models_cache(self) -> Path | None:
        """Where the cloud's model list (§11.4) is cached: <config_dir>/pools/<pool>/models.json."""
        if self.config_dir is None:
            return None
        return self.config_dir / "pools" / self.cloud_pool / "models.json"

    @property
    def effective_models_json(self) -> Path:
        """The cached cloud list when present, else the shipped bootstrap list."""
        c = self.cloud_models_cache
        return c if c is not None and c.exists() else self.models_json

    @property
    def plan_cache_file(self) -> Path | None:
        """§11.6: the cloud's decisions, kept across restarts (None = memory only)."""
        return (self.config_dir / "plan_cache.json") if self.config_dir is not None else None

    @property
    def cloud_api_key_file(self) -> Path | None:
        return (self.config_dir / "cloud_api_key") if self.config_dir is not None else None

    @property
    def effective_cloud_api_key(self) -> str | None:
        """Environment first, then the file the `login` command writes."""
        if self.cloud_api_key:
            return self.cloud_api_key
        f = self.cloud_api_key_file
        if f is not None and f.exists():
            return f.read_text().strip() or None
        return None

    # ── provider API keys ───────────────────────────────────────────────────────────────────────────
    # These are the user's own keys with the commercial vendors, not credentials of ours: the daemon
    # calls the vendor with them and they never leave the machine (the cloud never calls an LLM and is
    # never sent a provider key). The environment names are the vendors' own, because a user who already
    # works with these APIs has them set; the `providers set` command writes the file form otherwise.
    PROVIDER_ENV = {"openai": ("OPENAI_API_KEY",),
                    "xai": ("XAI_API_KEY",),
                    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
                    "anthropic": ("ANTHROPIC_API_KEY",)}

    @property
    def provider_keys_dir(self) -> Path | None:
        return (self.config_dir / "providers") if self.config_dir is not None else None

    def provider_key_file(self, provider: str) -> Path | None:
        d = self.provider_keys_dir
        return (d / provider) if d is not None else None

    def provider_key(self, provider: str) -> str | None:
        """The key for one vendor: environment first (the vendor's own name), then the saved file.

        Same precedence as the cloud key, so that a shell export always wins over what is on disk.
        """
        for name in self.PROVIDER_ENV.get(provider, ()):
            v = os.environ.get(name, "").strip()
            if v:
                return v
        f = self.provider_key_file(provider)
        if f is not None and f.exists():
            return f.read_text().strip() or None
        return None

    def provider_key_sources(self) -> dict[str, str | None]:
        """{provider: where the key came from} for `status` / `providers list`. Never the key itself."""
        out: dict[str, str | None] = {}
        for p, names in self.PROVIDER_ENV.items():
            src = next((n for n in names if os.environ.get(n, "").strip()), None)
            if src is None:
                f = self.provider_key_file(p)
                src = "file" if (f is not None and f.exists() and f.read_text().strip()) else None
            out[p] = src
        return out

    # resolved paths
    def _json_or_pkl(self, stem: str) -> Path:
        """The shipped JSON form; a pickle of the same name only as a fallback for development runs."""
        j, p = self.artifacts_dir / f"{stem}.json", self.artifacts_dir / f"{stem}.pkl"
        return p if (p.exists() and not j.exists()) else j

    @property
    def dispatcher_file(self) -> Path:
        """The ONNX multilingual MiniLM-L12 classifier. The LASER file is used only when it is the one
        present (development runs)."""
        onnx = self.artifacts_dir / "dispatcher_onnx_ml12_fmt.json"
        return onnx if onnx.exists() else self._json_or_pkl("dispatcher_laser_fmt")

    @property
    def speed_csv(self) -> Path:
        """The user's calibrated table (config_dir, written by `calibrate`) wins over the shipped one."""
        return self._calibrated_or_shipped("speed_latest.csv")

    @property
    def speed_by_task_csv(self) -> Path:
        """Always the shipped table: expected completion length is a model property, not a machine one."""
        return self.artifacts_dir / "speed_by_task_latest.csv"

    def _calibrated_or_shipped(self, name: str) -> Path:
        if self.config_dir is not None and (self.config_dir / name).exists():
            return self.config_dir / name
        return self.artifacts_dir / name

    @property
    def calibration_dir(self) -> Path | None:
        """Where `calibrate` writes; None when there is no config dir (then results cannot persist)."""
        return self.config_dir

    @property
    def rules_path(self) -> Path | None:
        """Where the rules file belongs, whether or not it is there yet.

        The daemon re-reads the file when it changes, so it needs the path of a
        file that does not exist yet as well (someone writes their first rules against a running
        daemon). `effective_rules_file` stays the "is there one now" answer the reports use.
        """
        if self.rules_file is not None:
            return self.rules_file
        if self.config_dir is None:
            return None
        return self.config_dir / "routing_rules.yaml"

    @property
    def effective_rules_file(self) -> Path | None:
        p = self.rules_path
        return p if p is not None and p.exists() else None

    @property
    def effective_cache_dir(self) -> Path | None:
        """None disables the embedding cache (e.g. tests, or no writable config dir)."""
        if self.cache_dir is not None:
            return self.cache_dir
        return (self.config_dir / "emb_cache") if self.config_dir is not None else None

    @property
    def effective_records_db(self) -> Path | None:
        if self.records_db is not None:
            return self.records_db
        return (self.config_dir / "records.sqlite") if self.config_dir is not None else None

    @property
    def is_loopback(self) -> bool:
        return self.host in ("127.0.0.1", "localhost", "::1")
