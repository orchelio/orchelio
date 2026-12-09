"""CLI: each command against a Service on a FakeBackend; `serve` is only checked for its guard."""

import json

import pytest
from local_brain import local_gains, local_selector  # sibling test module: the local selection, or skip

from orchelio.branding import PACKAGE_NAME, RESERVED_MODEL_ID
from orchelio_core.pool import Pool, model_meta_from_list
from orchelio_daemon import cli
from orchelio_daemon.backend import FakeBackend
from orchelio_daemon.service import Service
from orchelio_daemon.settings import Settings

MODEL_LIST = [
    {"name": "org/Big", "alias": "big", "reason_effort": "", "cost_input": 0.08, "cost_output": 0.40},
    {"name": "org/Mid", "alias": "mid", "reason_effort": "", "cost_input": 0.017, "cost_output": 0.085},
]
SPEED = {"org/Big": {"sec_per_in_token": 0.015, "sec_per_out_token": 0.177},
         "org/Mid": {"sec_per_in_token": 0.0035, "sec_per_out_token": 0.048}}
OUT_TOK = {("org/Big", "gen"): 270, ("org/Mid", "gen"): 200}
STATS = {"GENERAL": {"Big": {"accuracy": 80.0, "count": 100}, "Mid": {"accuracy": 55.0, "count": 100}}}
MSGS = [{"role": "user", "content": "What is the capital of France?"}]


class FakeDispatcher:
    def predict(self, texts):
        return ["GENERAL"] * len(texts)


def make_service(tmp_path, installed=None):
    settings = Settings(config_dir=tmp_path)
    pool = Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats=STATS, table={"GENERAL": "Big"},
                speed_by_name=SPEED, out_tok_by_task=OUT_TOK, version="test-pool")
    be = FakeBackend({"big": "big says hi", "mid": "mid says hi"}, installed=installed)
    # local mode: the pool carries the statistics and the optional local selector selects and computes
    # the "worth adding" list (local_brain.py)
    return Service(settings, backend=be, pool=pool, dispatcher=FakeDispatcher(), selector=local_selector(),
                   gains_fn=local_gains())


def run(argv, svc):
    lines = []
    code = cli.main(argv, service_factory=lambda s: svc, out=lines.append)
    return code, "\n".join(lines)


class TestCommands:
    def test_version(self):
        code, text = run(["version"], None)
        assert code == 0 and text

    def test_status_local_mode_with_tables(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid"])       # the test pool carries statistics = local mode
        code, text = run(["status"], svc)
        assert code == 0 and "Routing pool: 1/2" in text and "ollama pull big" in text
        assert "Cloud: not used (routing=local)" in text and "Rules: none" in text
        assert "Last 24 h: 0 request(s)" in text

    def test_status_flags_missing_key(self, tmp_path):
        svc = make_service(tmp_path)
        svc.pool.stats = {}                                   # v1 install: no tables, no key …
        svc.selector = svc.gains_fn = None                    # … and no local selection (published daemon)
        code, text = run(["status"], svc)
        assert code == 1 and "Cloud: no cloud API key" in text and "cheapest" in text
        assert "Needs attention:" in text and "login <cloud API key>" in text
        assert "\033[" not in text                            # captured output (not a TTY): no colour codes

    def test_status_flags_missing_classifier(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid"])
        svc.brain_available = False                           # e.g. Intel Mac + Python 3.14 (no onnxruntime)
        svc.classifier_note = "onnx backend needs onnxruntime: onnxruntime has no Intel-Mac wheel for " \
                              "Python 3.14; use Python 3.13 or older"
        code, text = run(["status"], svc)
        assert code == 1 and "Needs attention:" in text
        assert "the classifier is not available" in text and "Intel-Mac wheel" in text
        assert svc.classifier_warning and "no classifier" in svc.classifier_warning

    def test_classifier_off_is_not_a_problem(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid"])
        svc.brain_available = False
        svc.classifier_note = "disabled by ORCHELIO_CLASSIFIER=off"
        svc.settings.classifier = "off"                        # the user turned it off deliberately
        code, text = run(["status"], svc)
        assert code == 0 and "the classifier is not available" not in text
        assert svc.classifier_warning is None

    def test_highlight_attention_colours_only_the_block(self):
        text = ("Cloud: fine\nNeeds attention:\n  - the cloud is not reachable\n"
                "  - Ollama is not reachable\nLast 24 h: 0")
        out = cli.highlight_attention(text).split("\n")
        assert out[0] == "Cloud: fine" and out[4] == "Last 24 h: 0"
        assert all(line.startswith("\033[1;33m") and line.endswith("\033[0m") for line in out[1:4])

    def test_providers_never_takes_the_key_on_the_command_line(self, tmp_path):
        """A secret on a command line lands in the shell history, so `set` only asks for it or reads
        stdin. This is also why the key is not a positional argument the parser would accept."""
        with pytest.raises(SystemExit):     # argparse rejects the extra word
            cli.build_parser().parse_args(["providers", "set", "anthropic", "sk-ant-secret"])

    def test_providers_set_list_rm_keeps_the_key_owner_only_and_masked(self, tmp_path, monkeypatch):
        """The user's vendor keys stay on this machine. `list` must never print a usable key."""
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.setattr("getpass.getpass", lambda prompt="": "sk-ant-0123456789abcdef")
        lines: list[str] = []
        code = cli.main(["--config-dir", str(tmp_path), "providers", "set", "anthropic"], out=lines.append)
        path = tmp_path / "providers" / "anthropic"
        assert code == 0 and path.read_text().strip() == "sk-ant-0123456789abcdef"
        assert oct(path.stat().st_mode & 0o777) == "0o600"
        assert oct(path.parent.stat().st_mode & 0o777) == "0o700"

        lines.clear()
        assert cli.main(["--config-dir", str(tmp_path), "providers", "list"], out=lines.append) == 0
        shown = "\n".join(lines)
        assert "sk-ant-0123456789abcdef" not in shown      # masked, never usable
        assert "sk-ant…cdef" in shown and "anthropic" in shown
        assert "openai" in shown and "no key" in shown      # the three vendors without a key are listed

        lines.clear()
        assert cli.main(["--config-dir", str(tmp_path), "providers", "rm", "anthropic"],
                        out=lines.append) == 0
        assert not path.exists() and "removed" in lines[-1]

    def test_providers_warns_when_an_export_shadows_the_saved_key(self, tmp_path, monkeypatch):
        """The environment wins over the file (same precedence as the cloud key), so saving a key while
        a stale export is set would otherwise look like it had no effect."""
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-from-the-environment")
        monkeypatch.setattr("getpass.getpass", lambda prompt="": "sk-ant-just-saved")
        lines: list[str] = []
        assert cli.main(["--config-dir", str(tmp_path), "providers", "set", "anthropic"],
                        out=lines.append) == 0
        assert any("ANTHROPIC_API_KEY" in ln and "wins" in ln for ln in lines)
        s = Settings(config_dir=tmp_path)
        assert s.provider_key("anthropic") == "sk-ant-from-the-environment"
        assert s.provider_key_sources()["anthropic"] == "ANTHROPIC_API_KEY"

    def test_providers_set_and_list_work_for_a_vendor_outside_the_table(self, tmp_path, monkeypatch):
        """A vendor declared in rules.models with its own `backend`: `set` and `list` must not look
        up an environment variable for it, which only the four measured vendors have."""
        (tmp_path / "routing_rules.yaml").write_text(
            "models:\n  - ref: {provider: localapi, model: falcon3:1b}\n    quality: 6\n"
            "    price: {input: 0.1, output: 0.4}\n    backend: openai_compat\n"
            "    base_url: http://127.0.0.1:11434/v1\n")
        lines: list[str] = []
        assert cli.main(["--config-dir", str(tmp_path), "providers", "list"], out=lines.append) == 0
        assert any(ln.startswith("   localapi") and "no key" in ln and "providers set localapi" in ln
                   for ln in lines)
        monkeypatch.setattr("getpass.getpass", lambda prompt="": "dummy-key-0123456789")
        lines.clear()
        assert cli.main(["--config-dir", str(tmp_path), "providers", "set", "localapi"],
                        out=lines.append) == 0
        assert (tmp_path / "providers" / "localapi").read_text().strip() == "dummy-key-0123456789"
        lines.clear()
        assert cli.main(["--config-dir", str(tmp_path), "providers", "list"], out=lines.append) == 0
        assert any("localapi" in ln and "dummy-…6789" in ln for ln in lines)
        assert "dummy-key-0123456789" not in "\n".join(lines)

    def test_serve_says_when_there_is_no_cloud_api_key(self, tmp_path, monkeypatch, capsys):
        """A daemon started without the key must say so, or the user cannot tell that no model
        selection is happening. The notice is printed before uvicorn starts (which is stubbed here);
        `effective_cloud_api_key` is a property, not a method."""
        monkeypatch.delenv("ORCHELIO_CLOUD_API_KEY", raising=False)
        monkeypatch.setattr("uvicorn.run", lambda *a, **k: None)
        code = cli.main(["--config-dir", str(tmp_path), "serve"])
        shown = capsys.readouterr().err        # the serve notices go to stderr, next to uvicorn's own
        assert code == 0
        assert "no Orchelio Cloud API Key" in shown and "login <key>" in shown

    def test_rules_says_where_the_file_is_and_what_it_means(self, tmp_path):
        """`rules` answers the three questions someone has about routing_rules.yaml: where it goes,
        whether the daemon understood it, and what is wrong with it."""
        from orchelio_daemon.glyphs import BAD, OK, WARN

        svc = make_service(tmp_path, installed=["mid"])
        code, text = run(["rules"], svc)                      # no file yet: not an error, a hint
        assert code == 0 and text.startswith(WARN)
        assert str(tmp_path / "routing_rules.yaml") in text and "no rules file" in text

        (tmp_path / "routing_rules.yaml").write_text(
            "default_priority: {quality: 8, cost: 2, speed: 0}\n"
            "routes:\n"
            "  - when: {format: code}\n"
            "    use: {provider: ollama, model: mid}\n"
            '  - when: {regex: "(?i)translate"}\n'
            "    use: dynamic\n")
        code, text = run(["rules"], svc)
        assert code == 0 and str(tmp_path / "routing_rules.yaml") in text
        assert f"{OK} 2 route(s)" in text and "fallback AI Routing" in text
        assert "q=8 c=2 s=0" in text                          # the priority the file sets by default
        assert "format=code" in text and "ollama/mid" in text
        assert 'regex="(?i)translate"' in text and "use: dynamic" in text
        assert "no restart is needed" in text

        # a route naming a model this machine does not have never runs: say so, and exit non-zero
        (tmp_path / "routing_rules.yaml").write_text(
            "routes:\n  - when: {format: code}\n    use: {provider: ollama, model: big}\n")
        code, text = run(["rules"], svc)
        assert code == 1 and WARN in text and "big" in text and "ollama pull" in text

        # a file that does not parse: the exit code tells a script, and the text says where it hurts
        (tmp_path / "routing_rules.yaml").write_text("routes:\n  - when: {}\n    use: nonsense\n")
        code, text = run(["rules"], svc)
        assert code == 2 and text.startswith(BAD) and "was not read" in text

    def test_rules_init_without_a_terminal_points_at_the_flags(self, tmp_path):
        """`rules init` is a dialogue (test_rules_wizard.py). Here only the no-terminal case: the
        flag form is shown and nothing is written."""
        from orchelio_daemon.glyphs import BAD

        svc = make_service(tmp_path, installed=["mid"])
        lines = []
        code = cli.main(["rules", "init"], service_factory=lambda s: svc, out=lines.append, interactive=False)
        assert code == 2 and lines[0].startswith(BAD) and "--preset" in "\n".join(lines)
        assert not (tmp_path / "routing_rules.yaml").exists()

    def test_rules_json_is_the_parsed_file(self, tmp_path):
        svc = make_service(tmp_path, installed=["mid"])
        (tmp_path / "routing_rules.yaml").write_text(
            "routes:\n  - when: {format: code}\n    use: {provider: ollama, model: mid}\n")
        code, text = run(["rules", "--json"], svc)
        data = json.loads(text)
        assert code == 0 and data["exists"] and data["rules"]["routes"][0]["use"]["model"] == "mid"

    def test_tail_and_explain_without_an_id_say_which_llm_answered(self, tmp_path):
        """A tool's user (Continue, Open WebUI) sees only the answer, so the terminal and `tail` are
        where "which LLM answered" lives. `explain` with no id is the last request."""
        from orchelio_daemon.glyphs import WARN

        svc = make_service(tmp_path, installed=["big", "mid"])
        code, text = run(["tail"], svc)                      # nothing recorded yet
        assert code == 0 and text.startswith(WARN) and "no requests" in text
        code, text = run(["explain"], svc)
        assert code == 1 and "no requests" in text

        svc.chat(RESERVED_MODEL_ID, MSGS, priority={"quality": 4, "cost": 3, "speed": 3})
        svc.chat("mid", MSGS)                                # a pass-through, for the second line

        code, text = run(["tail"], svc)
        lines = text.strip().split("\n")
        assert code == 0 and len(lines) == 2
        assert "GENERAL/gen" in lines[0] and "q4c3s3" in lines[0] and "→ mid" in lines[0]
        assert "pass-through" in lines[1] and "→ mid" in lines[1] and "passthrough" in lines[1]

        code, text = run(["tail", "-n", "1"], svc)           # the newest only
        assert code == 0 and text.count("\n") == 0 and "pass-through" in text

        code, text = run(["explain"], svc)                   # no id: the last request
        assert code == 0 and text.startswith("request req_") and "Pass-through to mid" in text

    def test_serve_prints_one_line_per_request_streamed_or_not(self, tmp_path):
        """`serve` wires Service.on_request; one line per request, printed when the request is over.
        A streamed request stores its record twice (once to hand the generator over), which must not
        print two lines — the first with 0.0 s."""
        import time as _time

        svc = make_service(tmp_path, installed=["big"])
        lines: list[str] = []
        svc.on_request = lambda rec: lines.append(rec.line(svc.pool))
        svc.chat(RESERVED_MODEL_ID, MSGS, priority={"quality": 10, "cost": 0, "speed": 0})
        assert len(lines) == 1 and "→ big" in lines[0] and "q10c0s0" in lines[0]

        rid, outcome, chunks, _ = svc.chat(RESERVED_MODEL_ID, MSGS, stream=True,
                                           priority={"quality": 10, "cost": 0, "speed": 0})
        assert outcome is None and chunks is not None
        assert len(lines) == 1                      # nothing printed while the answer streams
        text = "".join(c.text for c in chunks)
        svc.finish_stream(rid, text_len=len(text), prompt_tokens=1, completion_tokens=1,
                          started=_time.perf_counter() - 0.5)
        assert len(lines) == 2 and "→ big" in lines[1] and "0.5s" in lines[1]

    def test_every_outcome_carries_its_glyph(self, tmp_path, monkeypatch):
        """✅ done, ⚠️ done but something still needs doing, ❌ did not work. Without them a first-time
        user cannot tell a success from a warning, so the glyph is part of the output, and the exit
        code agrees with it."""
        from orchelio_daemon.glyphs import BAD, OK, WARN

        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        monkeypatch.setattr("getpass.getpass", lambda prompt="": "sk-ant-0123456789abcdef")
        lines: list[str] = []
        assert cli.main(["--config-dir", str(tmp_path), "providers", "set", "anthropic"],
                        out=lines.append) == 0
        assert lines[0].startswith(OK)                      # saved

        lines.clear()                                        # nothing to remove: it worked, but say so
        assert cli.main(["--config-dir", str(tmp_path), "providers", "rm", "openai"],
                        out=lines.append) == 0
        assert lines[0].startswith(WARN)

        lines.clear()                                        # an empty key saves nothing: a failure
        monkeypatch.setattr("getpass.getpass", lambda prompt="": "  ")
        assert cli.main(["--config-dir", str(tmp_path), "providers", "set", "openai"],
                        out=lines.append) == 2
        assert lines[0].startswith(BAD)

        lines.clear()                                        # list: a glyph marks the vendors ready
        assert cli.main(["--config-dir", str(tmp_path), "providers", "list"], out=lines.append) == 0
        ready = [ln for ln in lines if ln.startswith(OK)]
        assert len(ready) == 1 and "anthropic" in ready[0]
        assert all(not ln.startswith((OK, WARN, BAD)) for ln in lines if "no key" in ln)

        lines.clear()                                        # a bad cloud key is rejected before saving
        assert cli.main(["--config-dir", str(tmp_path), "login", "not-a-key"], out=lines.append) == 2
        assert lines[0].startswith(BAD)

    def test_login_saves_key_and_checks_it(self, tmp_path, monkeypatch):
        class Fake:
            def __init__(self, ok):
                self.ok = ok

            def status(self):
                if not self.ok:
                    from orchelio_daemon.cloud_client import CloudUnavailable
                    raise CloudUnavailable("unauthorized", "unknown cloud API key")
                return {"plan": "free", "quota": {"used": 3, "limit": 10000}, "pools": ["ollama-q4"]}

            def close(self):
                pass

        lines = []
        code = cli.main(["--config-dir", str(tmp_path), "login", "ock_abc"], out=lines.append,
                        cloud_factory=lambda s, k: Fake(ok=True))
        assert code == 0 and (tmp_path / "cloud_api_key").read_text().strip() == "ock_abc"
        assert "plan" not in lines[0] and "3/10,000" in lines[0]        # there are no plans to name
        assert "usage statistics" in lines[1] and "/legal/privacy" in lines[1]    # said once, with the key
        assert oct((tmp_path / "cloud_api_key").stat().st_mode & 0o777) == "0o600"
        # a running daemon keeps the key it started with: login must say to restart it
        monkeypatch.setattr(cli, "_daemon_listening", lambda s, timeout_s=0.5: True)
        code = cli.main(["--config-dir", str(tmp_path), "login", "ock_abc"], out=lines.append,
                        cloud_factory=lambda s, k: Fake(ok=True))
        assert code == 0 and f"restart it ({PACKAGE_NAME} serve) to use this one" in lines[-1]
        monkeypatch.setattr(cli, "_daemon_listening", lambda s, timeout_s=0.5: False)
        code = cli.main(["--config-dir", str(tmp_path), "login", "ock_bad"], out=lines.append,
                        cloud_factory=lambda s, k: Fake(ok=False))
        assert code == 1 and "did not accept" in lines[-1]
        code = cli.main(["--config-dir", str(tmp_path), "login", "nope"], out=lines.append)
        assert code == 2

    def test_calibrate_and_bad_model(self, tmp_path):
        svc = make_service(tmp_path)
        code, text = run(["calibrate", "--models", "mid", "-n", "1"], svc)
        assert code == 0 and "measured 1 model(s)" in text and (tmp_path / "speed_latest.csv").exists()
        code, text = run(["calibrate", "--models", "nope"], svc)
        assert code == 2 and "not a pool model" in text

    def test_explain_and_stats_after_requests(self, tmp_path):
        svc = make_service(tmp_path)
        rid, *_ = svc.chat(RESERVED_MODEL_ID, MSGS, priority={"quality": 10, "cost": 0, "speed": 0})
        svc.chat(RESERVED_MODEL_ID, MSGS, priority={"quality": 5, "cost": 5, "speed": 0})
        svc.chat("mid", MSGS)                                            # pass-through
        code, text = run(["explain", rid], svc)
        assert code == 0 and "Classified as GENERAL" in text and "Answered by big" in text
        code, text = run(["explain", rid, "--json"], svc)
        assert code == 0 and json.loads(text)["request_id"] == rid
        code, text = run(["explain", "req_nope"], svc)
        assert code == 1
        code, text = run(["stats"], svc)
        assert code == 0 and "Requests (last 7d): 3 (routed 2, pass-through 1)" in text
        assert "vs always big" in text
        code, text = run(["stats", "--since", "all", "--json"], svc)
        assert code == 0 and json.loads(text)["routed"] == 2
        # the records are on disk: a fresh Service on the same config dir still explains the request
        again = make_service(tmp_path)
        assert again.record(rid) is not None

    def test_since_parsing(self):
        assert cli.parse_since("all") is None and cli.parse_since(None) is None
        assert cli.parse_since("24h") < cli.parse_since("1h") < cli.parse_since("10m")
        with pytest.raises(Exception, match="24h"):
            cli.parse_since("yesterday")

    def test_stats_bad_since_is_a_message_not_a_traceback(self, tmp_path):
        code, text = run(["stats", "--since", "yesterday"], make_service(tmp_path))
        assert code == 2 and "--since 'yesterday'" in text and "10m" in text

    def test_warmup_loads_classifier_once(self, tmp_path):
        svc = make_service(tmp_path)
        assert svc.warmup() >= 0.0 and svc.dispatcher is not None
        svc.brain_available = False
        assert svc.warmup() == 0.0

    def test_serve_refuses_non_loopback_without_token(self, monkeypatch):
        s = Settings(host="0.0.0.0", config_dir=None)
        assert cli.cmd_serve(s, log_level="info") == 2


CLOUD_LIST = [{"id": "big", "provider": "ollama", "name": "org/Big", "family": "t", "cost_input": 0.08,
               "cost_output": 0.40, "max_wq": None, "cold_load_ms": None},
              {"id": "new", "provider": "ollama", "name": "org/New", "family": "t", "cost_input": 0.02,
               "cost_output": 0.10, "max_wq": None, "cold_load_ms": None}]


class TestTableRefresh:
    """`status`, `rules …` and `calibrate` fetch the model list before reading it. Reading only the
    cache `serve` has written would show a user who switched pools with ORCHELIO_CLOUD_POOL and ran the
    CLI alone the list from the last `serve` on that pool, and `rules init` would pick its defaults
    from it."""

    @staticmethod
    def _cloud_service(tmp_path, handler):
        import httpx

        from orchelio_daemon.cloud_client import CloudClient

        settings = Settings(config_dir=tmp_path, cloud_api_key="ock_test", cloud_pool="ollama-q4")
        pool = Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats={}, version="old")   # the stale cache
        be = FakeBackend({"big": "hi", "mid": "hi", "new": "hi"}, installed=["mid", "new"])
        client = CloudClient("https://cloud.test", "ock_test", pool_name="ollama-q4",
                             transport=httpx.MockTransport(handler))
        return Service(settings, backend=be, pool=pool, dispatcher=FakeDispatcher(), cloud=client)

    def test_status_shows_the_cloud_list_not_the_cache(self, tmp_path):
        import httpx

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/cloud/v1/pools/ollama-q4/models":
                return httpx.Response(200, json={"pool": "ollama-q4", "pool_version": "2026-10-30",
                                                 "models": CLOUD_LIST})
            if request.url.path == "/cloud/v1/status":
                return httpx.Response(200, json={"plan": "free", "pools": ["ollama-q4"], "quota": {}})
            return httpx.Response(404, json={})

        svc = self._cloud_service(tmp_path, handler)
        code, text = run(["status"], svc)
        # the pool this screen describes
        assert svc.pool.version == "2026-10-30"
        assert sorted(svc.pool.alias_of(m) for m in svc.pool.model_ids) == ["big", "new"]
        assert "Model list: 2026-10-30 from the cloud (2 models, updated)" in text
        assert "Routing pool: 1/2" in text                           # new is installed, mid is gone
        assert (tmp_path / "pools" / "ollama-q4" / "models.json").exists()     # cached for `serve` too

    def test_status_keeps_the_cache_when_the_cloud_does_not_answer(self, tmp_path):
        import httpx

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down")

        svc = self._cloud_service(tmp_path, handler)
        code, text = run(["status"], svc)
        assert svc.pool.version == "old"
        assert "Model list: not refreshed (connect:" in text and "using version old (2 models)" in text
        assert "Cloud: NOT reachable" in text and code == 1

    def test_rules_init_candidates_come_from_the_cloud_list(self, tmp_path):
        import httpx

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/cloud/v1/pools/ollama-q4/models":
                return httpx.Response(200, json={"pool": "ollama-q4", "pool_version": "2026-10-30",
                                                 "models": CLOUD_LIST})
            return httpx.Response(404, json={})

        svc = self._cloud_service(tmp_path, handler)
        lines = []
        cli.main(["rules", "init", "--print", "--yes"], service_factory=lambda s: svc,
                 out=lines.append, interactive=False)
        assert svc.pool.version == "2026-10-30"
        assert [c.alias for c in svc.wizard_context().candidates] == ["new"]   # not the stale mid

    def test_commands_that_do_not_read_the_table_do_not_fetch_it(self, tmp_path):
        import httpx

        calls = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(request.url.path)
            return httpx.Response(404, json={})

        svc = self._cloud_service(tmp_path, handler)
        run(["tail"], svc)
        assert calls == []
