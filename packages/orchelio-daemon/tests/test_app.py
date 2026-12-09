"""Contract tests for the HTTP layer: every endpoint's shape and error envelope, against a Service built
on a FakeBackend and a tiny pool (no Ollama, no LASER). Responses are validated with the SDK's contract
types, so a drift between contract_v1.md's types and the server fails here."""

import json
import os

import pytest
from fastapi.testclient import TestClient
from local_brain import local_gains, local_selector  # sibling test module: the local selection, or skip

from orchelio.branding import RESERVED_MODEL_ID
from orchelio.schemas import (
    PRESETS,
    ErrorResponse,
    ExplainResponse,
    HealthResponse,
    ModelList,
    RouteResponse,
    Rules,
    VersionResponse,
    parse_model_alias,
)
from orchelio_core.pool import Pool, model_meta_from_list
from orchelio_daemon.app import create_app
from orchelio_daemon.backend import BackendError, FakeBackend
from orchelio_daemon.glyphs import OK, WARN
from orchelio_daemon.records import parse_since
from orchelio_daemon.service import Service
from orchelio_daemon.settings import Settings

MODEL_LIST = [
    {"name": "org/Big", "alias": "big", "reason_effort": "", "cost_input": 0.08, "cost_output": 0.40},
    {"name": "org/Mid", "alias": "mid", "reason_effort": "", "cost_input": 0.017, "cost_output": 0.085},
    {"name": "org/Tiny", "alias": "tiny", "reason_effort": "", "cost_input": 0.0027, "cost_output": 0.0135},
]
SPEED = {"org/Big": {"sec_per_in_token": 0.015, "sec_per_out_token": 0.177},
         "org/Mid": {"sec_per_in_token": 0.0035, "sec_per_out_token": 0.048},
         "org/Tiny": {"sec_per_in_token": 0.00086, "sec_per_out_token": 0.0117}}
OUT_TOK = {("org/Big", "gen"): 270, ("org/Mid", "gen"): 200, ("org/Tiny", "gen"): 260,
           ("org/Big", "mc"): 2, ("org/Mid", "mc"): 2, ("org/Tiny", "mc"): 3,
           ("org/Big", "code"): 40, ("org/Mid", "code"): 60, ("org/Tiny", "code"): 70}
STATS = {"GENERAL": {"Big": {"accuracy": 80.0, "count": 100}, "Mid": {"accuracy": 55.0, "count": 100},
                     "Tiny": {"accuracy": 27.0, "count": 100}},
         "MATH": {"Big": {"accuracy": 93.0, "count": 100}, "Mid": {"accuracy": 76.0, "count": 100},
                  "Tiny": {"accuracy": 12.0, "count": 100}}}


class FakeDispatcher:
    def __init__(self, category="GENERAL"):
        self.category = category

    def predict(self, texts):
        return [self.category] * len(texts)


def make_client(replies=None, installed=None, dispatcher=None, rules=None, settings=None):
    settings = settings or Settings(config_dir=None)   # no on-disk config / cache in tests
    pool = Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats=STATS, table={"GENERAL": "Big"},
                speed_by_name=SPEED, out_tok_by_task=OUT_TOK, version="test-pool")
    be = FakeBackend(replies if replies is not None else {"big": "big says hi", "mid": "mid says hi",
                                                          "tiny": "tiny says hi"},
                     installed=installed)
    # local mode: the pool carries the statistics and the optional local selector selects and computes
    # the "worth adding" list (local_brain.py)
    svc = Service(settings, backend=be, pool=pool, dispatcher=dispatcher or FakeDispatcher(), rules=rules,
                  selector=local_selector(), gains_fn=local_gains())
    app = create_app(settings, service=svc)
    return TestClient(app), svc, be


MSGS = [{"role": "user", "content": "What is the capital of France?"}]


class TestMeta:
    def test_version_and_health(self):
        c, _, _ = make_client()
        v = VersionResponse.model_validate(c.get("/version").json())
        assert v.contract_version == "1.0" and v.pool_version == "test-pool"
        h = HealthResponse.model_validate(c.get("/healthz").json())
        assert h.status == "ok" and h.backend.reachable and h.backend.models == 3

    def test_health_degraded_when_backend_down(self):
        c, svc, be = make_client()
        be.list_models = lambda: (_ for _ in ()).throw(BackendError("down", kind="unavailable"))
        assert HealthResponse.model_validate(c.get("/healthz").json()).status == "degraded"

    def test_models_lists_reserved_presets_and_installed(self):
        # the presets are listed so a tool with only a model picker can pick a User Priority
        c, _, _ = make_client(installed=["big", "tiny"])
        ml = ModelList.model_validate(c.get("/v1/models").json())
        presets = [f"{RESERVED_MODEL_ID}:{p}" for p in PRESETS]
        assert [m.id for m in ml.data] == [RESERVED_MODEL_ID, *presets, "big", "tiny"]
        assert ml.data[0].owned_by == RESERVED_MODEL_ID
        assert all(m.owned_by == RESERVED_MODEL_ID for m in ml.data[1 : 1 + len(presets)])
        assert ml.data[-1].owned_by == "ollama"
        # every listed preset really parses as a routed alias (contract §3)
        for pid in presets:
            assert parse_model_alias(pid).routed and parse_model_alias(pid).priority is not None

    def test_request_id_header_roundtrip(self):
        c, _, _ = make_client()
        r = c.get("/version", headers={"X-Request-Id": "req_custom"})
        assert r.headers["X-Request-Id"] == "req_custom"

    def test_a_callers_own_request_id_is_what_the_record_is_keyed_by(self):
        """Contract §0: a request that sends X-Request-Id gets it back.

        /v1/chat/completions must not make its own id instead: a tool that passes a correlation id
        would get a different one back, and `explain <its id>` would find nothing. The answer's `id`
        keeps the caller's id whole (dropping 4 characters blindly would turn `live-1` into
        `chatcmpl-e-1`).
        """
        c, _, _ = make_client()
        r = c.post("/v1/chat/completions", headers={"X-Request-Id": "live-1"},
                   json={"model": RESERVED_MODEL_ID, "messages": MSGS})
        assert r.status_code == 200
        assert r.headers["X-Request-Id"] == "live-1"
        assert r.json()["id"] == "chatcmpl-live-1"          # the whole id, not a sliced one
        ex = ExplainResponse.model_validate(c.get("/v1/explain/live-1").json())
        assert "big" in ex.summary or "mid" in ex.summary   # the record is there under the caller's id

    def test_a_route_recommendation_keeps_the_callers_request_id(self):
        c, _, _ = make_client()
        r = c.post("/v1/route", headers={"X-Request-Id": "corr-42"},
                   json={"messages": MSGS, "priority": {"quality": 10, "cost": 0, "speed": 0}})
        assert r.status_code == 200
        assert r.headers["X-Request-Id"] == "corr-42" and r.json()["request_id"] == "corr-42"

    def test_an_unusable_request_id_falls_back_to_a_generated_one(self):
        """The id arrives from outside and lands in the records database and in the answer's `id`, so a
        too-long or non-printable one is replaced rather than stored. The request itself still succeeds."""
        c, _, _ = make_client()
        for bad in ("x" * 129, "has space", "tab\there", "ctrl\x01"):
            r = c.post("/v1/chat/completions", headers={"X-Request-Id": bad},
                       json={"model": RESERVED_MODEL_ID, "messages": MSGS})
            assert r.status_code == 200
            rid = r.headers["X-Request-Id"]
            assert rid != bad and rid.startswith("req_")
            assert r.json()["id"] == "chatcmpl-" + rid[4:]

    def test_stats_endpoint_matches_the_cli_numbers(self):
        # contract §1 (v1): GET /v1/stats = the JSON of `<cmd> stats --json`, window via ?since=
        c, svc, _ = make_client()
        c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS})
        body = c.get("/v1/stats").json()
        assert body["since"] == "7d" and body["requests"] == 1 and "plan_sources" in body
        assert body["vs_biggest"] == svc.stats(since=parse_since("7d"))["vs_biggest"]
        assert c.get("/v1/stats?since=all").json()["since"] == "all"
        r = c.get("/v1/stats?since=yesterday")
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_request"


class TestStatusSeesTheRunningDaemonsConfiguration:
    """A daemon answers requests while reading its keys and tables from wherever it was started,
    so a leftover daemon from another shell looks healthy and is not the one you think you are using.
    `status` cannot see that from outside the process, so the process reports it.
    """

    def test_live_status_says_which_configuration_it_started_with(self, tmp_path):
        settings = Settings(config_dir=tmp_path, cloud_pool="mixed")
        pool = Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats=STATS, version="t")
        svc = Service(settings, backend=FakeBackend({}), pool=pool, dispatcher=FakeDispatcher())
        cfg = svc.live_status()["config"]
        assert cfg["config_dir"] == str(tmp_path)
        assert cfg["cloud_pool"] == "mixed"
        assert cfg["ollama_url"] == settings.ollama_url
        assert cfg["models_json"] == str(settings.effective_models_json)

    def test_status_flags_a_daemon_that_predates_this_command(self, tmp_path, monkeypatch):
        """A daemon running older code does not report a configuration at all. A check that only
        compares configurations would miss exactly that case:
        an old daemon answers, and an answer makes everything look fine.
        """
        svc = Service(Settings(config_dir=tmp_path), backend=FakeBackend({}),
                      pool=Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats=STATS, version="t"),
                      dispatcher=FakeDispatcher())
        monkeypatch.setattr(svc, "probe_daemon",
                            lambda timeout_s=1.0: {"pid": 1, "uptime_s": 1_200_000})  # no "config"
        text, code = svc.status_report()
        assert "does not report its configuration" in text
        assert "predates this command" in text and code != 0

    def test_the_probe_of_a_daemon_beyond_loopback_sends_the_daemon_api_key(self, tmp_path, monkeypatch):
        """In a container the daemon listens on 0.0.0.0 and therefore asks for the Daemon API Key.
        Without it the probe got a 401 and `status` said "not running" next to a daemon that was
        answering."""
        import orchelio_daemon.service as service_module
        seen: dict = {}

        class _Answer:
            status_code = 200

            def json(self):
                return {"pid": 1}

        def fake_get(url, timeout, headers):
            seen.update(url=url, headers=headers)
            return _Answer()

        monkeypatch.setattr(service_module.httpx, "get", fake_get)
        svc = Service(Settings(config_dir=tmp_path, host="0.0.0.0", daemon_api_key="k"),
                      backend=FakeBackend({}),
                      pool=Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats=STATS, version="t"),
                      dispatcher=FakeDispatcher())
        assert svc.probe_daemon() == {"pid": 1}
        assert seen["url"].startswith("http://127.0.0.1:")
        assert seen["headers"] == {"Authorization": "Bearer k"}

    def test_status_shows_the_daemons_vendor_keys_not_this_shells(self, tmp_path, monkeypatch):
        """A daemon started in a shell that exported OPENAI_API_KEY=local calls OpenAI and gets a 401,
        while `status` in another shell would print "Provider keys: none". The reverse can happen too
        (a daemon started with the variable removed, `status` claiming a key)."""
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        settings = Settings(config_dir=tmp_path)
        rows = [*MODEL_LIST, {"name": "vendor/Sol", "alias": "sol", "provider": "openai",
                              "cost_input": 2.0, "cost_output": 10.0, "cost_unit": "usd_per_mtok"}]
        pool = Pool(meta_by_mid=model_meta_from_list(rows), stats=STATS, version="t")
        svc = Service(settings, backend=FakeBackend({}), pool=pool, dispatcher=FakeDispatcher())
        assert svc.provider_key_sources().get("openai") is None        # this shell has none
        monkeypatch.setattr(svc, "probe_daemon", lambda timeout_s=1.0: {
            "pid": 7, "uptime_s": 60, "providers": {"openai": "OPENAI_API_KEY"},
            "config": {"config_dir": str(tmp_path), "ollama_url": settings.ollama_url,
                       "cloud_url": settings.cloud_url, "cloud_pool": settings.cloud_pool,
                       "models_json": str(settings.effective_models_json)}})
        text, _ = svc.status_report()
        assert "Provider keys: openai (OPENAI_API_KEY) (as the running daemon has them)" in text
        assert "different vendor keys (openai)" in text

    def test_status_flags_a_daemon_started_with_a_different_config_dir(self, tmp_path, monkeypatch):
        """A daemon left running from a shell that exported ORCHELIO_CONFIG_DIR keeps answering while
        reading another directory's keys."""
        settings = Settings(config_dir=tmp_path / "mine")
        pool = Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats=STATS, version="t")
        svc = Service(settings, backend=FakeBackend({}), pool=pool, dispatcher=FakeDispatcher())
        monkeypatch.setattr(svc, "probe_daemon", lambda timeout_s=1.0: {
            "pid": 999, "uptime_s": 120, "config": {"config_dir": "/tmp/orchelio-test",
                                                    "ollama_url": settings.ollama_url,
                                                    "cloud_url": settings.cloud_url,
                                                    "cloud_pool": settings.cloud_pool,
                                                    "models_json": "models.json"}})
        text, code = svc.status_report()
        assert "/tmp/orchelio-test" in text
        assert "disagree on config_dir" in text
        assert "different config_dir" in text        # and it is listed under Needs attention
        assert code != 0                             # a non-zero exit, like the other problems


class TestMultipleBackends:
    """A model is served by its own vendor's backend, chosen per model."""

    def _mixed(self):
        """A pool with one local model and one commercial one."""
        rows = [{"name": "org/Big", "alias": "big", "reason_effort": "",
                 "cost_input": 0.08, "cost_output": 0.40},
                {"name": "claude-haiku-5-5", "alias": "claude-haiku-5-5", "reason_effort": "medium",
                 "provider": "anthropic", "backend": "messages", "cost_input": 0.10,
                 "cost_output": 0.50, "cost_unit": "usd_per_mtok", "logprobs": False}]
        return Pool(meta_by_mid=model_meta_from_list(rows), stats={}, version="mixed")

    def test_each_call_goes_to_the_backend_that_serves_that_model(self):
        from orchelio_daemon.backend import MultiBackend

        local = FakeBackend({"big": "from ollama"}, installed=["big"])
        vendor = FakeBackend({"claude-haiku-5-5": "from anthropic"}, installed=["claude-haiku-5-5"])
        pool = self._mixed()
        alias_provider = {m["alias"]: m["provider"] for m in pool.meta_by_mid.values()}
        mb = MultiBackend({"ollama": local, "anthropic": vendor}, default=local,
                          provider_of=lambda a: alias_provider.get(a, "ollama"))

        assert mb.chat("big", MSGS).text == "from ollama"
        assert mb.chat("claude-haiku-5-5", MSGS).text == "from anthropic"
        assert [c[0] for c in local.calls] == ["big"]          # neither backend saw the other's model
        assert [c[0] for c in vendor.calls] == ["claude-haiku-5-5"]
        # the fleet-wide questions cover every backend, so a model is a candidate only while its
        # vendor's backend reports it (which is how a missing API key keeps a model out)
        assert sorted(mb.list_models()) == ["big", "claude-haiku-5-5"]
        # a name no backend claims is local
        assert mb.backend_for("someones-own-model:latest") is local
        assert mb.provider_of_model("claude-haiku-5-5") == "anthropic"

    def test_models_list_and_route_name_each_models_own_vendor(self):
        """Contract §2: uniqueness is the (provider, model) pair, so one provider for the whole list
        would make a mixed answer ambiguous."""
        svc = Service(Settings(config_dir=None), backend=FakeBackend({}, installed=["big"]),
                      pool=self._mixed(), dispatcher=FakeDispatcher())
        assert svc.provider_of_alias("big") == "ollama"
        assert svc.provider_of_alias("claude-haiku-5-5") == "anthropic"
        assert svc.provider_of_alias("not-in-the-pool") == "ollama"

    def test_confidence_gate_is_offered_only_while_some_model_can_supply_logprobs(self):
        """A gate needs per-token logprobs. Whether a model has them is a property of the model (all
        four commercial ones answer no), not of a single backend."""
        rows = [{"name": "claude-haiku-5-5", "alias": "claude-haiku-5-5", "reason_effort": "medium",
                 "provider": "anthropic", "backend": "messages", "cost_input": 0.10,
                 "cost_output": 0.50, "logprobs": False}]
        commercial_only = Pool(meta_by_mid=model_meta_from_list(rows), stats={}, version="c")
        assert not any(m.get("logprobs", True) for m in commercial_only.meta_by_mid.values())
        assert any(m.get("logprobs", True) for m in self._mixed().meta_by_mid.values())


class TestRoute:
    def test_route_returns_model_and_alternatives(self):
        c, _, _ = make_client()
        r = c.post("/v1/route", json={"messages": MSGS, "priority": {"quality": 10, "cost": 0, "speed": 0}})
        assert r.status_code == 200
        resp = RouteResponse.model_validate(r.json())
        assert resp.model.model == "big" and resp.model.provider == "ollama"
        assert [a.model for a in resp.alternatives] == ["mid", "tiny"]
        assert r.headers["X-Request-Id"] == resp.request_id

    def test_route_default_priority_and_target(self):
        c, _, _ = make_client()
        r = c.post("/v1/route", json={"messages": MSGS, "target": ["mid", "tiny"]})
        resp = RouteResponse.model_validate(r.json())
        # default 4/3/3: cost and speed weigh in, so the choice is among the targets only (never big)
        assert resp.model.model in ("mid", "tiny")
        assert {a.model for a in resp.alternatives} | {resp.model.model} == {"mid", "tiny"}
        q10 = c.post("/v1/route", json={"messages": MSGS, "target": ["mid", "tiny"],
                                        "priority": {"quality": 10, "cost": 0, "speed": 0}})
        assert RouteResponse.model_validate(q10.json()).model.model == "mid"   # quality only: 55 > 27

    def test_route_only_installed(self):
        c, _, _ = make_client(installed=["tiny"])
        r = c.post("/v1/route", json={"messages": MSGS})
        assert RouteResponse.model_validate(r.json()).model.model == "tiny"

    def test_route_errors(self):
        c, _, _ = make_client()
        bad = c.post("/v1/route", json={"messages": MSGS, "priority": {"quality": 8, "cost": 3, "speed": 0}})
        assert bad.status_code == 400
        err = ErrorResponse.model_validate(bad.json()).error
        assert err.code == "invalid_priority" and "sum to 10" in err.message
        assert err.details["errors"][0]["loc"] == ["priority"]
        unknown = c.post("/v1/route", json={"messages": MSGS, "foo": 1})
        assert unknown.status_code == 400 and unknown.json()["error"]["code"] == "invalid_request"
        none = c.post("/v1/route", json={"messages": MSGS, "target": ["nope"]})
        assert none.status_code == 422 and none.json()["error"]["code"] == "no_candidates"


class TestChat:
    def test_routed_non_stream_openai_shape(self):
        c, svc, be = make_client()
        r = c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS,
                                                 "priority": {"quality": 10, "cost": 0, "speed": 0}})
        assert r.status_code == 200
        j = r.json()
        assert j["object"] == "chat.completion" and j["model"] == "big"
        assert j["choices"][0]["message"]["content"] == "big says hi"
        assert j["usage"]["total_tokens"] == j["usage"]["prompt_tokens"] + j["usage"]["completion_tokens"]
        assert [call[0] for call in be.calls] == ["big"]
        rid = r.headers["X-Request-Id"]
        ex = ExplainResponse.model_validate(c.get(f"/v1/explain/{rid}").json())
        assert "GENERAL" in ex.summary and "big" in ex.summary and ex.details["plan_kind"] == "single"

    def test_alias_priority_and_preset(self):
        c, _, be = make_client()
        r = c.post("/v1/chat/completions", json={"model": f"{RESERVED_MODEL_ID}:q5c5s0", "messages": MSGS})
        assert r.json()["model"] == "mid"
        r2 = c.post("/v1/chat/completions", json={"model": f"{RESERVED_MODEL_ID}:frugal", "messages": MSGS})
        assert r2.json()["model"] == "mid"
        bad = c.post("/v1/chat/completions", json={"model": f"{RESERVED_MODEL_ID}:q9c9s9", "messages": MSGS})
        assert bad.status_code == 400 and bad.json()["error"]["code"] == "invalid_request"

    def test_passthrough_and_model_not_found(self):
        c, _, be = make_client()
        r = c.post("/v1/chat/completions", json={"model": "tiny", "messages": MSGS})
        assert r.status_code == 200 and r.json()["model"] == "tiny"
        assert r.json()["choices"][0]["message"]["content"] == "tiny says hi"
        nf = c.post("/v1/chat/completions", json={"model": "gpt-9", "messages": MSGS})
        assert nf.status_code == 404 and nf.json()["error"]["code"] == "model_not_found"

    def test_failover_shows_in_model_and_explain(self):
        c, _, _ = make_client(replies={"big": BackendError("oom", model="big", kind="oom"),
                                       "mid": "mid ok", "tiny": "t"})
        r = c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS,
                                                 "priority": {"quality": 10, "cost": 0, "speed": 0}})
        assert r.status_code == 200 and r.json()["model"] == "mid"
        ex = c.get(f"/v1/explain/{r.headers['X-Request-Id']}").json()
        assert "failover" in ex["details"]["decision"]
        assert any("failed (oom)" in t for t in ex["details"]["trace"])

    def test_rule_decided_plan_fails_over_too(self):
        """A plan decided by a rule carries runners-up: without them one failure of the fixed model
        (a tool's empty request at start-up, a timeout) would come back as an error. The next model
        answers, and explain says which rule decided and that a runner-up answered."""
        from orchelio.schemas import Rules

        rules = Rules.model_validate({"routes": [{"when": {"category": "GENERAL"},
                                                   "use": {"provider": "ollama", "model": "big"}}]})
        c, _, _ = make_client(replies={"big": BackendError("oom", model="big", kind="oom"),
                                       "mid": "mid ok", "tiny": "t"}, rules=rules)
        plan = c.post("/v1/route", json={"messages": MSGS}).json()
        assert plan["model"]["model"] == "big"
        assert [a["model"] for a in plan["alternatives"]] == ["mid", "tiny"]
        r = c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS})
        assert r.status_code == 200 and r.json()["model"] == "mid"
        ex = c.get(f"/v1/explain/{r.headers['X-Request-Id']}").json()
        assert "static rule #1 matched" in ex["summary"] and "failover" in ex["details"]["decision"]

    def test_all_backends_down_is_502(self):
        down = {a: BackendError("down", model=a) for a in ("big", "mid", "tiny")}
        c, _, _ = make_client(replies=down)
        r = c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS})
        assert r.status_code == 502 and r.json()["error"]["code"] == "backend_unavailable"

    def test_invalid_bodies(self):
        c, _, _ = make_client()
        assert c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID}).status_code == 400
        empty = c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": []})
        assert empty.status_code == 400
        r = c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS,
                                                 "priority": {"quality": 5, "cost": 5}})
        assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_priority"

    def test_openai_fields_and_multipart_content_accepted(self):
        c, _, be = make_client()
        body = {"model": RESERVED_MODEL_ID, "temperature": 0.2, "max_tokens": 50, "user": "u1",
                "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]}
        assert c.post("/v1/chat/completions", json=body).status_code == 200
        assert be.calls[-1][1] == [{"role": "user", "content": "hi"}]


def _read_sse(resp) -> tuple[list[dict], bool]:
    frames, done = [], False
    for line in resp.iter_lines():
        if not line.startswith("data: "):
            continue
        payload = line[len("data: "):]
        if payload == "[DONE]":
            done = True
            break
        frames.append(json.loads(payload))
    return frames, done


class TestStreaming:
    def test_single_plan_streams_openai_chunks(self):
        c, _, _ = make_client(replies={"big": "one two three", "mid": "m", "tiny": "t"})
        body = {"model": RESERVED_MODEL_ID, "messages": MSGS, "stream": True,
                "priority": {"quality": 10, "cost": 0, "speed": 0}}
        with c.stream("POST", "/v1/chat/completions", json=body) as r:
            assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
            rid = r.headers["X-Request-Id"]
            frames, done = _read_sse(r)
        assert done and frames[0]["object"] == "chat.completion.chunk" and frames[0]["model"] == "big"
        text = "".join(f["choices"][0]["delta"].get("content", "") for f in frames)
        assert text == "one two three" and frames[-1]["choices"][0]["finish_reason"] == "stop"
        assert "usage" in frames[-1]
        ex = c.get(f"/v1/explain/{rid}").json()
        assert ex["details"]["decision"] == "single (streamed)"

    def test_usage_comes_from_the_neutral_chunk_fields_when_a_backend_fills_them(self):
        """The final chunk carries `prompt_tokens` / `completion_tokens`, so a backend that is not
        Ollama does not have to invent Ollama's `prompt_eval_count` / `eval_count` inside `raw`.
        `FakeBackend` still fills only `raw`, which is how the fallback stays covered elsewhere.
        """
        from orchelio_daemon.backend import Chunk
        from orchelio_daemon.backend import FakeBackend as FB

        class NeutralOnly(FB):
            def chat_stream(self, model, messages, *, options=None):
                self.calls.append((model, messages, {"options": options, "stream": True}))
                yield Chunk(text="hello", done=False)
                yield Chunk(text="", done=True, prompt_tokens=11, completion_tokens=7)   # no raw at all

        be = NeutralOnly({"tiny": "hello"}, installed=["big", "mid", "tiny"])
        pool = Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats=STATS, table={"GENERAL": "Big"},
                    speed_by_name=SPEED, out_tok_by_task=OUT_TOK, version="test-pool")
        svc = Service(Settings(config_dir=None), backend=be, pool=pool, dispatcher=FakeDispatcher())
        c = TestClient(create_app(Settings(config_dir=None), service=svc))
        with c.stream("POST", "/v1/chat/completions",
                      json={"model": "tiny", "messages": MSGS, "stream": True}) as r:
            frames, done = _read_sse(r)
        assert done
        usage = frames[-1]["usage"]
        assert usage == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}

    def test_stream_passthrough(self):
        c, _, _ = make_client(replies={"big": "b", "mid": "m", "tiny": "streamed tiny"})
        with c.stream("POST", "/v1/chat/completions",
                      json={"model": "tiny", "messages": MSGS, "stream": True}) as r:
            frames, done = _read_sse(r)
        text = "".join(f["choices"][0]["delta"].get("content", "") for f in frames)
        assert done and text == "streamed tiny"


class TestAuth:
    def test_token_required_when_not_loopback(self):
        s = Settings(host="0.0.0.0", daemon_api_key="s3cret", config_dir=None)
        c, _, _ = make_client(settings=s)
        assert c.get("/version").status_code == 401
        assert c.get("/version").json()["error"]["code"] == "unauthorized"
        assert c.get("/version", headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert c.get("/healthz").status_code == 200   # health is open

    def test_no_token_on_loopback(self):
        c, _, _ = make_client()
        assert c.get("/version").status_code == 200

    @pytest.mark.parametrize("header", [
        "Bearer wrong",                      # another key
        "Bearer s3cre",                      # the key cut short
        "Bearer s3cret1",                    # the key with something after it
        "Bearer S3CRET",                     # the key in another case
        "s3cret",                            # the key without "Bearer "
        "bearer s3cret",                     # the scheme in another case (the contract says "Bearer")
        "Bearer  s3cret",                    # two spaces
        "Bearer ",                           # no key
        "",                                  # an empty header
        "Bearer s3crét".encode("latin-1"),   # not ASCII: refused, and the comparison does not raise
    ])
    def test_wrong_tokens_are_refused(self, header):
        s = Settings(host="0.0.0.0", daemon_api_key="s3cret", config_dir=None)
        c, _, _ = make_client(settings=s)
        r = c.get("/version", headers={"Authorization": header})
        assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"

    def test_no_header_is_refused(self):
        s = Settings(host="0.0.0.0", daemon_api_key="s3cret", config_dir=None)
        c, _, _ = make_client(settings=s)
        r = c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS})
        assert r.status_code == 401 and r.json()["error"]["code"] == "unauthorized"


@pytest.mark.parametrize("path", ["/v1/explain/req_missing"])
def test_explain_unknown(path):
    c, _, _ = make_client()
    r = c.get(path)
    assert r.status_code == 404 and r.json()["error"]["code"] == "request_not_found"


class TestOpenAIFieldsAndRuleModels:
    """Contract §3 (honoured OpenAI fields) and §7 (`rules.models`)."""

    def test_max_tokens_and_stop_reach_the_backend(self):
        c, svc, be = make_client()
        c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS, "max_tokens": 32,
                                             "stop": "###", "temperature": 0.7, "n": 1, "user": "u",
                                             "priority": {"quality": 10, "cost": 0, "speed": 0}})
        opts = be.calls[-1][2]["options"]
        assert opts["num_predict"] == 32 and opts["stop"] == ["###"] and opts["temperature"] == 0.7
        assert opts["num_ctx"] == 4096
        c.post("/v1/chat/completions", json={"model": "tiny", "messages": MSGS, "max_tokens": 5})
        assert be.calls[-1][2]["options"]["num_predict"] == 5     # pass-through too
        # options do not leak into the next request
        c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS,
                                             "priority": {"quality": 10, "cost": 0, "speed": 0}})
        last = be.calls[-1][2]["options"]
        assert "num_predict" not in last and last["temperature"] == 0

    def test_routed_runs_measured_decoding_passthrough_keeps_ollama_defaults(self):
        from orchelio_daemon.backend import OllamaBackend
        c, svc, be = make_client()
        c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS,
                                             "priority": {"quality": 10, "cost": 0, "speed": 0}})
        routed = be.calls[-1][2]["options"]
        assert routed["temperature"] == 0.0 and routed["think"] is False
        c.post("/v1/chat/completions", json={"model": "tiny", "messages": MSGS})
        passthrough = be.calls[-1][2]["options"]
        assert "temperature" not in passthrough and "think" not in passthrough
        assert passthrough["num_ctx"] == 4096
        # the real backend turns `think` into the request-level field, only for thinking-capable models
        ob = OllamaBackend()
        p = ob._payload("qwen3:8b", MSGS, {"temperature": 0.0, "think": False}, stream=False)
        assert p["think"] is False and "think" not in p["options"]
        p2 = ob._payload("gemma3:4b", MSGS, {"temperature": 0.0, "think": False}, stream=False)
        assert "think" not in p2 and "think" not in p2["options"]
        # gemma4 thinks by default: it must receive the field too, or its thinking eats num_predict
        # and a short answer comes back empty
        p4 = ob._payload("gemma4:12b", MSGS, {"temperature": 0.0, "think": False}, stream=False)
        assert p4["think"] is False and "think" not in p4["options"]
        p3 = ob._payload("qwen3:8b", MSGS, {"num_ctx": 4096}, stream=False)
        assert "think" not in p3                                   # Ollama's default applies

    def test_declared_model_becomes_a_candidate(self):
        from orchelio.schemas import Rules
        rules = Rules.model_validate({"models": [{"ref": {"provider": "ollama", "model": "my-ft:latest"},
                                                  "quality": 9, "context_window": 2048}]})
        c, svc, be = make_client(replies={"big": "b", "mid": "m", "tiny": "t", "my-ft:latest": "mine"},
                                 rules=rules)
        r = c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS,
                                                 "priority": {"quality": 10, "cost": 0, "speed": 0}})
        assert r.json()["model"] == "my-ft:latest" and r.json()["choices"][0]["message"]["content"] == "mine"
        assert svc.executor.context_overrides == {"my-ft:latest": 2048}
        r2 = c.post("/v1/route", json={"messages": MSGS, "priority": {"quality": 10, "cost": 0, "speed": 0}})
        assert RouteResponse.model_validate(r2.json()).model.model == "my-ft:latest"
        # not installed → not a candidate
        c3, _, _ = make_client(replies={"big": "b", "mid": "m", "tiny": "t"}, rules=rules)
        r3 = c3.post("/v1/route", json={"messages": MSGS, "priority": {"quality": 10, "cost": 0, "speed": 0}})
        assert RouteResponse.model_validate(r3.json()).model.model == "big"

    def test_declaring_a_measured_model_is_an_error(self):
        from orchelio.schemas import Rules
        rules = Rules.model_validate({"models": [{"ref": {"provider": "ollama", "model": "mid"},
                                                  "quality": 9}]})
        c, _, _ = make_client(rules=rules)
        r = c.post("/v1/route", json={"messages": MSGS})
        assert r.status_code == 400 and "measured DB" in r.json()["error"]["message"]


class TestBaseInstallWithoutClassifier:
    """Classifier off (or its file / backend missing): routed requests still work, on GENERAL stats."""

    def test_chat_and_route_fall_back_to_general(self):
        settings = Settings(config_dir=None, classifier="off")
        pool = Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats=STATS, table={"GENERAL": "Big"},
                    speed_by_name=SPEED, out_tok_by_task=OUT_TOK, version="test-pool")
        be = FakeBackend({"big": "big says hi", "mid": "mid says hi", "tiny": "tiny says hi"})
        svc = Service(settings, backend=be, pool=pool, selector=local_selector())   # no dispatcher injected
        assert not svc.brain_available and svc.dispatcher is None
        c = TestClient(create_app(settings, service=svc))
        r = c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS,
                                                 "priority": {"quality": 10, "cost": 0, "speed": 0}})
        assert r.status_code == 200 and r.json()["model"] == "big"
        ex = c.get(f"/v1/explain/{r.headers['X-Request-Id']}").json()
        assert "no classifier installed, assuming GENERAL" in ex["summary"]
        assert "Classifier: not available (disabled" in svc.pool_report()

    def test_classifier_availability_notes(self, tmp_path):
        from orchelio_daemon.service import _classifier_available
        s = Settings(config_dir=None, artifacts_dir=tmp_path)            # no dispatcher file at all
        ok, note = _classifier_available(s)
        assert not ok and "classifier file missing" in note
        (tmp_path / "dispatcher_onnx_ml12_fmt.json").write_text(
            json.dumps({"embedding": {"backend": "onnx", "model_name": "x"}, "head": {}}))
        ok, note = _classifier_available(s)
        assert ok and note == "onnx"                                      # onnxruntime etc. are standard deps
        (tmp_path / "dispatcher_onnx_ml12_fmt.json").write_text(
            json.dumps({"embedding": {"backend": "laser"}, "head": {}}))
        ok, note = _classifier_available(s)
        assert ok == (__import__("importlib").util.find_spec("laserembeddings") is not None)
        if not ok:
            assert "laser backend needs laserembeddings" in note


class TestClassifyTiming:
    def test_explain_carries_classify_ms(self):
        import time as _t

        class SlowDispatcher(FakeDispatcher):
            def predict(self, texts):
                _t.sleep(0.02)
                return super().predict(texts)

        c, svc, _ = make_client(dispatcher=SlowDispatcher())
        r = c.post("/v1/route", json={"messages": MSGS, "priority": {"quality": 10, "cost": 0, "speed": 0}})
        ex = c.get(f"/v1/explain/{r.json()['request_id']}").json()
        d = ex["details"]
        assert d["classify_ms"] >= 15 and d["router_ms"] >= d["classify_ms"]
        assert "(classify" in ex["summary"]


class TestStep4Service:
    """Pool version from models.json, circuit breaker in routing, reload penalty, doctor, calibrate."""

    def test_pool_version_from_models_json(self, tmp_path):
        from orchelio_daemon.pool_manager import pool_version_from_models_json
        (tmp_path / "models.json").write_text(json.dumps({"version": "2026-09-16", "models": MODEL_LIST}))
        assert pool_version_from_models_json(tmp_path / "models.json") == "2026-09-16"

    def test_tripped_model_is_not_a_candidate(self):
        c, svc, be = make_client(replies={"big": BackendError("oom", model="big", kind="oom"),
                                          "mid": "mid says hi", "tiny": "tiny says hi"},
                                 settings=Settings(config_dir=None, failure_threshold=1))
        body = {"model": RESERVED_MODEL_ID, "messages": MSGS,
                "priority": {"quality": 10, "cost": 0, "speed": 0}}
        r = c.post("/v1/chat/completions", json=body)
        assert r.json()["model"] == "mid"                       # failover, and big trips
        assert svc.monitor.is_excluded("Big")
        r2 = c.post("/v1/route", json={"messages": MSGS, "priority": {"quality": 10, "cost": 0, "speed": 0}})
        resp = RouteResponse.model_validate(r2.json())
        assert resp.model.model == "mid" and [a.model for a in resp.alternatives] == ["tiny"]
        ex = c.get(f"/v1/explain/{resp.request_id}").json()
        assert "temporarily excluded after failures: big" in ex["summary"]

    def test_reload_penalty_changes_speed_sensitive_choice(self):
        # at 6/0/4 mid (55 pt, fast) beats big (80 pt, slow) while mid is resident; once mid is unloaded
        # its 60 s reload makes it the slowest candidate and big wins
        c, svc, be = make_client()
        svc.pool.speed_by_name = {**SPEED, "org/Mid": {**SPEED["org/Mid"], "cold_load_ms": 60000.0}}
        pri = {"quality": 6, "cost": 0, "speed": 4}
        be.loaded = ["mid"]
        svc.monitor.refresh_loaded(be, force=True)
        r = c.post("/v1/route", json={"messages": MSGS, "priority": pri})
        assert RouteResponse.model_validate(r.json()).model.model == "mid"
        be.loaded = ["big"]
        svc.monitor.refresh_loaded(be, force=True)
        r2 = c.post("/v1/route", json={"messages": MSGS, "priority": pri})
        assert RouteResponse.model_validate(r2.json()).model.model == "big"

    def test_pool_report_and_calibrate_via_service(self, tmp_path):
        s = Settings(config_dir=tmp_path)
        c, svc, be = make_client(installed=["big", "mid", "other:1b"], settings=s)
        rep = svc.pool_report()
        assert "Routing pool: 2/3" in rep and "ollama pull tiny" not in rep      # tiny adds nothing
        assert "pass-through only): other:1b" in rep and "shipped defaults" in rep
        res = svc.calibrate(mids=["Mid"], n=1)
        assert res["measured"] == ["Mid"] and (tmp_path / "speed_latest.csv").exists()
        assert "calibrated on this machine" in svc.pool_report()
        assert svc.pool.speed_by_name["org/Mid"]["sec_per_out_token"] is not None
        # the shipped table (if present in data/) was copied first: its models keep their rows next to org/Mid
        if (s.artifacts_dir / "speed_latest.csv").exists():
            assert len(svc.pool.speed_by_name) > 1
        assert "org/Big" not in svc.pool.speed_by_name       # never measured, never in the shipped table

    def test_calibrate_needs_config_dir(self):
        c, svc, be = make_client()
        with pytest.raises(Exception, match="config dir"):
            svc.calibrate(n=1)


class TestServesWhileAModelIsGenerating:
    """A long local answer must not freeze the daemon (it would stop answering /v1/stats and /healthz
    while an 8B model takes minutes on a CPU)."""

    def test_healthz_and_stats_answer_during_a_slow_chat(self, tmp_path):
        import threading
        import time as _time

        gate = threading.Event()

        def slow_reply(msgs):
            gate.wait(10)                  # the "model" generates until the test lets it finish
            return "done"

        c, svc, be = make_client(installed=["big"], settings=Settings(config_dir=tmp_path),
                                 replies={"big": slow_reply})
        got: dict = {}

        def ask():
            got["chat"] = c.post("/v1/chat/completions",
                                 json={"model": "big", "messages": [{"role": "user", "content": "hi"}]})

        th = threading.Thread(target=ask)
        th.start()
        _time.sleep(0.3)                   # the chat is now inside the model
        t0 = _time.perf_counter()
        assert c.get("/healthz").status_code == 200
        assert c.get("/v1/stats?since=1h").status_code == 200
        assert _time.perf_counter() - t0 < 2.0, "the daemon answered only after the model finished"
        gate.set()
        th.join(timeout=10)
        assert got["chat"].status_code == 200
        assert got["chat"].json()["choices"][0]["message"]["content"] == "done"


class TestRulesFileIsReadAgainWhenItChanges:
    """`routing_rules.yaml` is not read once at start: an edit must take effect without a restart, so
    every request compares the file's modification time and size."""

    ONE = "routes:\n  - when: {format: code}\n    use: {provider: ollama, model: mid}\n"
    TWO = (ONE + '  - when: {regex: "hello"}\n    use: {provider: ollama, model: tiny}\n')

    @staticmethod
    def _write(path, text, *, when: float) -> None:
        path.write_text(text)
        os.utime(path, (when, when))        # an explicit timestamp: the test must not race the clock

    def test_a_file_written_against_a_running_daemon_takes_effect(self, tmp_path):
        c, svc, _ = make_client(installed=["big", "mid"], settings=Settings(config_dir=tmp_path))
        notes: list[str] = []
        svc.notice = notes.append
        assert svc.rules is None                      # nothing on disk when it started
        rules_file = tmp_path / "routing_rules.yaml"
        self._write(rules_file, self.ONE, when=1_000_000.0)

        r = c.post("/v1/chat/completions", json={"model": "orchelio", "messages": MSGS})
        assert r.status_code == 200                   # the request itself picked the file up
        assert svc.rules is not None and len(svc.rules.routes) == 1
        assert notes and notes[-1].startswith(OK) and "reloaded" in notes[-1]

        self._write(rules_file, self.TWO, when=1_000_060.0)
        svc.refresh_rules()
        assert len(svc.rules.routes) == 2

    def test_a_file_that_does_not_parse_leaves_the_rules_alone_and_says_so_once(self, tmp_path):
        rules_file = tmp_path / "routing_rules.yaml"
        self._write(rules_file, self.ONE, when=1_000_000.0)
        c, svc, _ = make_client(installed=["big", "mid"], settings=Settings(config_dir=tmp_path))
        notes: list[str] = []
        svc.notice = notes.append
        assert len(svc.rules.routes) == 1

        self._write(rules_file, "routes:\n  - when: {format: code}\n    use: [not, a, model]\n",
                    when=1_000_060.0)
        svc.refresh_rules()
        assert len(svc.rules.routes) == 1                      # the good version is still in force
        assert len(notes) == 1 and notes[0].startswith(WARN) and "not read" in notes[0]
        svc.refresh_rules()                                    # same broken file: no second complaint
        assert len(notes) == 1

        self._write(rules_file, self.TWO, when=1_000_120.0)    # fixed: picked up without a restart
        svc.refresh_rules()
        assert len(svc.rules.routes) == 2 and notes[-1].startswith(OK)

    def test_an_empty_file_is_an_editor_mid_save_and_a_deleted_one_means_no_rules(self, tmp_path):
        rules_file = tmp_path / "routing_rules.yaml"
        self._write(rules_file, self.ONE, when=1_000_000.0)
        c, svc, _ = make_client(installed=["big", "mid"], settings=Settings(config_dir=tmp_path))
        notes: list[str] = []
        svc.notice = notes.append

        self._write(rules_file, "", when=1_000_060.0)          # zero bytes: wait for the content
        svc.refresh_rules()
        assert len(svc.rules.routes) == 1 and notes == []

        rules_file.unlink()                                     # gone: that really is "no rules"
        svc.refresh_rules()
        assert svc.rules is None
        assert len(notes) == 1 and notes[0].startswith(WARN) and "is gone" in notes[0]

    def test_a_broken_file_at_start_does_not_stop_the_daemon(self, tmp_path):
        """A typo in the file must not raise out of Service.__init__ (every command — `serve` included
        — would die with a YAML traceback). The daemon starts, serves, and complains."""
        rules_file = tmp_path / "routing_rules.yaml"
        self._write(rules_file, "routes:\n  - when: {format: code\n    use: dynamic\n", when=1_000_000.0)
        c, svc, _ = make_client(installed=["big", "mid"], settings=Settings(config_dir=tmp_path))
        assert svc.rules is None and svc.rules_error and "was not read" in svc.rules_error

        r = c.post("/v1/chat/completions", json={"model": "orchelio", "messages": MSGS})
        assert r.status_code == 200                      # it answers, by routing instead of by rules
        text, code = svc.status_report()
        assert code == 1 and "Rules:" in text and "rules file was not read" in text

        self._write(rules_file, self.ONE, when=1_000_060.0)     # correcting the file is enough
        svc.refresh_rules()
        assert svc.rules_error is None and len(svc.rules.routes) == 1

    def test_injected_rules_are_never_replaced_from_disk(self, tmp_path):
        """`/v1/route` can carry its own rules, and the tests inject theirs: a file on disk must not
        overwrite what the caller handed in."""
        rules = Rules.model_validate({"routes": [{"when": {"format": "code"},
                                                  "use": {"provider": "ollama", "model": "big"}}]})
        (tmp_path / "routing_rules.yaml").write_text(self.TWO)
        c, svc, _ = make_client(installed=["big", "mid"], rules=rules,
                                settings=Settings(config_dir=tmp_path))
        svc.refresh_rules()
        assert svc.rules is rules

    def test_status_says_where_to_write_the_file(self, tmp_path):
        """Where the rules file belongs is not obvious, so `status` names the path."""
        c, svc, _ = make_client(installed=["big"], settings=Settings(config_dir=tmp_path))
        text, _ = svc.status_report()
        assert str(tmp_path / "routing_rules.yaml") in text


class TestPassThroughIsVisible:
    """Changing only the base URL and keeping the old model name works (contract: installed names pass
    straight through), so something has to say that no routing happened."""

    def test_the_header_says_passthrough_and_the_note_is_printed_once(self, tmp_path):
        notes: list[str] = []
        c, svc, be = make_client(installed=["big", "mid"], settings=Settings(config_dir=tmp_path))
        svc.notice = notes.append
        r = c.post("/v1/chat/completions",
                   json={"model": "big", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 200
        assert r.headers["X-Orchelio-Plan-Source"] == "passthrough"
        assert len(notes) == 1 and 'asked for "big" by name' in notes[0]
        assert "orchelio" in notes[0]            # it names the id to use instead
        # a second pass-through does not repeat the note
        c.post("/v1/chat/completions", json={"model": "mid", "messages": [{"role": "user", "content": "hi"}]})
        assert len(notes) == 1
        # and a routed request keeps its own plan source
        r = c.post("/v1/chat/completions",
                   json={"model": "orchelio", "messages": [{"role": "user", "content": "hi"}]})
        assert r.headers["X-Orchelio-Plan-Source"] != "passthrough"

    def test_explain_and_status_say_nothing_was_routed(self, tmp_path):
        c, svc, be = make_client(installed=["big"], settings=Settings(config_dir=tmp_path))
        ids = []
        for _ in range(3):
            r = c.post("/v1/chat/completions",
                       json={"model": "big", "messages": [{"role": "user", "content": "hi"}]})
            ids.append(r.headers["X-Request-Id"])
        summary = c.get(f"/v1/explain/{ids[0]}").json()["summary"]
        assert "Pass-through to big" in summary and "no selection" in summary
        text, code = svc.status_report()
        assert "pass-through 3" in text
        # the warning only applies when a cloud API key says the user meant to route
        assert "named a model directly" not in text
        svc.settings.cloud_api_key = "ock_test"
        text, code = svc.status_report()
        assert "all 3 requests in the last 24 h named a model directly" in text and code == 1
