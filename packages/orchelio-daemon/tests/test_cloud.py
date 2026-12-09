"""The daemon asks the cloud for the plan and keeps working without it.

The cloud is an httpx.MockTransport; the backend is the FakeBackend from test_app."""

from __future__ import annotations

import json
from dataclasses import replace

import httpx
import pytest
from fastapi.testclient import TestClient
from local_brain import local_selector  # sibling test module: the optional local selection, or skip
from test_app import MODEL_LIST, MSGS, OUT_TOK, SPEED, STATS, FakeDispatcher  # sibling test module

from orchelio.branding import HEADER_PREFIX, RESERVED_MODEL_ID
from orchelio.schemas import Rules
from orchelio_core.pool import Pool, model_meta_from_list
from orchelio_daemon.app import create_app
from orchelio_daemon.backend import FakeBackend
from orchelio_daemon.cloud_client import CloudClient, PlanCache
from orchelio_daemon.service import Service, ServiceError
from orchelio_daemon.settings import Settings


class FakeCloud:
    """Scripted cloud: `mode` = ok | down | quota | timeout | no_candidates; records every request."""

    def __init__(self, mode: str = "ok", *, single: str = "mid", kind: str = "single", ttl_s: int = 0,
                 pool_version: str = "cloud-1", update_no: int = 7,
                 lease_until: str = "2099-01-01T00:00:00Z"):
        self.mode, self.single, self.kind, self.ttl_s = mode, single, kind, ttl_s
        self.pool_version, self.update_no, self.lease_until = pool_version, update_no, lease_until
        self.requests: list[dict] = []
        self.reports: list[dict] = []
        self.status_reads = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/cloud/v1/status":
            if self.mode == "down":
                return httpx.Response(503, json={"error": {"code": "cloud_unavailable", "message": "x"}})
            self.status_reads += 1
            return httpx.Response(200, json={"key": {"created": "2026-09-28T00:00:00Z", "revoked": False},
                                             "plan": "free", "pools": ["ollama-q4"],
                                             "quota": {"used": 7, "limit": 10000,
                                                       "resets_at": "2026-10-01T00:00:00Z"},
                                             "pool_versions": {"ollama-q4": self.pool_version},
                                             "monitor_update_no": self.update_no,
                                             "lease_until": self.lease_until,
                                             "usage": {"last_report_at": None, "consistent": True}})
        if request.url.path == "/cloud/v1/usage":
            if self.mode == "down":
                return httpx.Response(503, json={"error": {"code": "cloud_unavailable", "message": "x"}})
            body = json.loads(request.content)
            self.reports.append(body)
            n = sum(i["n"] for i in body["items"])
            return httpx.Response(200, json={"accepted": n, "rejected": 0, "details": [],
                                             "quota": {"used": 7 + n, "limit": 10000,
                                                       "resets_at": "2026-10-01T00:00:00Z"},
                                             "lease_until": self.lease_until})
        if request.url.path != "/cloud/v1/route":
            return httpx.Response(404, json={"error": {"code": "not_found", "message": "x"}})
        self.requests.append(json.loads(request.content))
        assert request.headers["Authorization"] == "Bearer ock_test"
        if self.mode == "down":
            return httpx.Response(503, json={"error": {"code": "cloud_unavailable",
                                                       "message": "maintenance"}})
        if self.mode == "timeout":
            raise httpx.ReadTimeout("slow")
        if self.mode == "quota":
            return httpx.Response(429, json={"error": {"code": "quota_exceeded", "message": "over",
                                                       "details": {"quota": {"used": 5, "limit": 5}}}})
        if self.mode == "no_candidates":
            return httpx.Response(422, json={"error": {"code": "no_candidates", "message": "none"}})
        if self.kind == "confidence_gate":
            plan = {"kind": "confidence_gate", "steps": ["tiny"], "escalation": "big",
                    "stop_rule": "confidence_ge_theta", "theta": 0.5,
                    "gate": {"model": "Tiny", "esc": "Big", "theta": 0.5}}
        else:
            steps = [self.single] if self.kind == "single" else ["tiny", "mid", "big"]
            plan = {"kind": self.kind, "steps": steps, "escalation": None,
                    "stop_rule": None if self.kind == "single" else "first_passing_visible_test",
                    "theta": None}
        return httpx.Response(200, json={
            "plan": plan,
            "single": self.single, "alternatives": ["big", "tiny"],
            "estimates": {"chosen": {"id": None, "cost": 0.4, "time_s": 2.0, "acc": 0.55},
                          "baseline": {"id": "big", "cost": 1.0, "time_s": 5.0, "acc": 0.80}},
            "rationale": "cloud says mid", "ttl_s": self.ttl_s, "pool_version": self.pool_version,
            "quota": {"used": 1, "limit": 10000, "resets_at": "2026-10-01T00:00:00Z"},
            "plan_token": f"tok.{len(self.requests)}", "monitor_update_no": self.update_no,
            "lease_until": self.lease_until})


def make_service(cloud: FakeCloud | None, *, rules: Rules | None = None, routing: str = "auto",
                 key: str | None = "ock_test", config_dir=None):
    settings = Settings(config_dir=config_dir, routing=routing, cloud_api_key=key)
    pool = Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats=STATS, table={"GENERAL": "Big"},
                speed_by_name=SPEED, out_tok_by_task=OUT_TOK, version="test-pool")
    be = FakeBackend({"big": "big says hi", "mid": "mid says hi", "tiny": "tiny says hi"})
    client = None
    if cloud is not None:
        client = CloudClient("https://cloud.test", "ock_test", pool_name="ollama-q4",
                             transport=httpx.MockTransport(cloud.handler))
    # without a cloud this is local mode: the pool carries the statistics and the optional local
    # selector selects (local_brain.py); with one, the selector is never consulted
    svc = Service(settings, backend=be, pool=pool, dispatcher=FakeDispatcher(), rules=rules, cloud=client,
                  selector=local_selector() if cloud is None else None)
    return svc, be


Q10 = {"quality": 10, "cost": 0, "speed": 0}
PLAN_SOURCE = HEADER_PREFIX + "Plan-Source"


class TestCloudRouting:
    def test_plan_comes_from_cloud_with_text_free_request(self):
        cloud = FakeCloud()
        svc, _ = make_service(cloud)
        plan = svc.plan_for(MSGS, Q10)
        assert plan.plan_source == "cloud" and plan.single == "Mid" and plan.steps == ["Mid"]
        assert plan.alternatives == ["Big", "Tiny"] and plan.estimates["baseline"]["id"] == "big"
        assert plan.rationale == "cloud says mid"
        req = cloud.requests[0]
        assert set(req) == {"category", "format", "in_tokens", "priority", "pool", "candidates", "declared",
                            "loaded", "speed", "tests_available", "conf_supported", "max_alternatives",
                            "daemon", "streaming"}
        assert req["declared"] == []
        # a non-streamed request says so, and the cloud then weighs completion time
        assert req["streaming"] is False
        assert "messages" not in req and req["category"] == "GENERAL" and req["pool"] == "ollama-q4"
        assert req["candidates"] == ["big", "mid", "tiny"] and req["priority"] == Q10
        assert req["speed"]["big"]["sec_per_out_token"] == SPEED["org/Big"]["sec_per_out_token"]
        assert req["speed"]["big"]["reload_s"] == 0.0 and req["daemon"]["version"]

    def test_composite_plan_maps_back_to_mids(self):
        svc, _ = make_service(FakeCloud(kind="cascade_sequential", single="big"))
        plan = svc.plan_for(MSGS, Q10, tests=["assert 1"])
        assert plan.kind == "cascade_sequential" and plan.steps == ["Tiny", "Mid", "Big"]
        assert plan.stop_rule == "first_passing_visible_test" and plan.single == "Big"

    def test_static_rule_never_calls_the_cloud(self):
        cloud = FakeCloud()
        rules = Rules.model_validate({"routes": [{"when": {"format": "gen"},
                                                  "use": {"provider": "ollama", "model": "tiny"}}]})
        svc, _ = make_service(cloud, rules=rules)
        plan = svc.plan_for(MSGS, Q10)
        assert plan.single == "Tiny" and plan.plan_source == "local" and cloud.requests == []

    def test_local_mode_uses_the_tables(self):
        svc, _ = make_service(None, routing="local")
        plan = svc.plan_for(MSGS, Q10)
        assert plan.plan_source == "local" and plan.single == "Big" and svc.cloud is None

    def test_auto_without_key_is_local(self):
        svc, _ = make_service(None, key=None)
        assert svc.cloud is None and svc.cloud_status() == {"mode": "local"}

    def test_no_key_and_no_tables_falls_back_to_cheapest(self):
        # v1 install without `login`: the light pool has no statistics → rules, then the cheapest model
        settings = Settings(config_dir=None, cloud_api_key=None)
        pool = Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats={}, speed_by_name=SPEED,
                    out_tok_by_task=OUT_TOK, version="light")
        be = FakeBackend({"big": "hi", "mid": "hi", "tiny": "hi"})
        svc = Service(settings, backend=be, pool=pool, dispatcher=FakeDispatcher())
        plan = svc.plan_for(MSGS, Q10)
        assert plan.plan_source == "default" and plan.single == "Tiny"
        assert plan.alternatives == ["Mid", "Big"]           # failover order without the cloud: next cheapest
        assert plan.fallback_reason.startswith("no cloud API key")
        rules = Rules.model_validate({"fallback": {"provider": "ollama", "model": "big"}})
        svc2 = Service(settings, backend=be, pool=pool, dispatcher=FakeDispatcher(), rules=rules)
        assert svc2.plan_for(MSGS, Q10).single == "Big"      # rules.fallback decides before the default


class TestFallbackChain:
    def test_down_without_cache_uses_cheapest_candidate(self):
        svc, _ = make_service(FakeCloud("down"))
        plan = svc.plan_for(MSGS, Q10)
        assert plan.plan_source == "default" and plan.single == "Tiny" and plan.kind == "single"
        assert plan.fallback_reason.startswith("http_503") and "cheapest" in plan.rationale
        counts = svc.cloud_status()["counts"]
        assert counts["default"] == 1 and counts["unavailable"] == 1

    def test_down_with_cache_reuses_last_plan(self):
        """A decision made under the current version is used before the cloud is even
        asked, so an outage is invisible for known shapes; an unknown shape still falls to default."""
        cloud = FakeCloud()
        svc, _ = make_service(cloud)
        first = svc.plan_for(MSGS, Q10)
        assert first.plan_source == "cloud" and len(svc.plan_cache) == 1
        cloud.mode = "down"
        second = svc.plan_for(MSGS, Q10)
        assert second.plan_source == "cache" and second.single == "Mid"
        assert second.fallback_reason is None and len(cloud.requests) == 1
        # a different request shape has no cache entry → the cloud is asked, is down → default
        third = svc.plan_for(MSGS, {"quality": 5, "cost": 5, "speed": 0})
        assert third.plan_source == "default" and third.fallback_reason.startswith("http_503")

    def test_a_version_stale_entry_is_the_outage_fallback(self):
        """The cloud moved to a new table version: the old decision is not used while the cloud
        answers (it is asked again), but it is better than nothing when the cloud is down."""
        cloud = FakeCloud()
        svc, _ = make_service(cloud)
        svc.plan_for(MSGS, Q10)
        cloud.pool_version = "cloud-2"
        assert svc.refresh_cloud_state()["pool_versions"] == {"ollama-q4": "cloud-2"}
        assert svc.plan_cache.usable() == 0                   # version-stale, kept
        again = svc.plan_for(MSGS, Q10)
        assert again.plan_source == "cloud" and len(cloud.requests) == 2
        assert svc.plan_cache.usable() == 1                   # remade under cloud-2
        cloud.update_no = 8                                  # a monitor exclusion happened
        svc.refresh_cloud_state()
        cloud.mode = "down"
        stale = svc.plan_for(MSGS, Q10)
        assert stale.plan_source == "cache" and stale.fallback_reason.startswith("http_503")

    def test_the_cache_survives_a_restart(self, tmp_path):
        cloud = FakeCloud()
        svc, _ = make_service(cloud, config_dir=tmp_path)
        assert svc.plan_for(MSGS, Q10).plan_source == "cloud"
        assert (tmp_path / "plan_cache.json").exists()
        svc2, _ = make_service(cloud, config_dir=tmp_path)        # a new process
        assert len(svc2.plan_cache) == 1 and svc2.plan_cache.version == "cloud-1"
        plan = svc2.plan_for(MSGS, Q10)
        assert plan.plan_source == "cache" and plan.single == "Mid" and len(cloud.requests) == 1
        assert plan.plan_token == "tok.1" and plan.estimates["baseline"]["id"] == "big"

    def test_cached_uses_are_reported_with_the_token_and_only_once(self, tmp_path):
        """§11.8: the first request of a shape is counted by the cloud when it answers; the ones the
        cache answers are reported — batched, with the decision's token, and never twice."""
        cloud = FakeCloud()
        svc, _ = make_service(cloud, config_dir=tmp_path)
        rid1, p1, _ = svc.route(MSGS, Q10)
        assert p1.plan_source == "cloud"
        for _ in range(3):
            rid, p, _ = svc.route(MSGS, Q10)
            assert p.plan_source == "cache"
        assert svc.cloud_status()["unreported"] == 3            # the cloud-sourced one is not queued
        resp = svc.report_usage()
        assert resp["accepted"] == 3 and len(cloud.reports) == 1
        item = cloud.reports[0]["items"][0]
        assert item == {"plan_token": "tok.1", "n": 3, "category": "GENERAL", "format": "gen",
                        "priority": Q10, "kind": "single", "plan_source": "cache",
                        "first_at": item["first_at"], "last_at": item["last_at"]}
        assert cloud.reports[0]["chain_head"] and cloud.reports[0]["daemon"]["version"]
        assert set(cloud.reports[0]) == {"daemon", "chain_head", "items"}      # no text, no ids
        assert svc.report_usage() is None and svc.cloud_status()["unreported"] == 0
        assert svc.store.meta_get("usage_chain_head") == cloud.reports[0]["chain_head"]

    def test_a_report_the_cloud_did_not_take_is_sent_with_the_next_one(self):
        cloud = FakeCloud()
        svc, _ = make_service(cloud)
        svc.route(MSGS, Q10)
        svc.route(MSGS, Q10)
        cloud.mode = "down"
        assert svc.report_usage() is None and svc.cloud_status()["unreported"] == 1
        cloud.mode = "ok"
        svc.route(MSGS, Q10)                                     # one more from the cache
        resp = svc.report_usage()
        assert resp["accepted"] == 2 and cloud.reports[-1]["items"][0]["n"] == 2
        assert svc.cloud_status()["unreported"] == 0

    def test_an_expired_lease_sends_known_shapes_back_to_the_cloud(self):
        cloud = FakeCloud(lease_until="2020-01-01T00:00:00Z")
        svc, _ = make_service(cloud)
        svc.plan_for(MSGS, Q10)
        assert svc.plan_cache.usable() == 0
        assert svc.plan_for(MSGS, Q10).plan_source == "cloud" and len(cloud.requests) == 2

    def test_quota_exceeded_keeps_working_and_is_counted(self):
        svc, _ = make_service(FakeCloud("quota"))
        plan = svc.plan_for(MSGS, Q10)
        # a cloud that does not say what the account chose: the default choice, the cheapest model
        # (the choices themselves are in test_no_balance.py)
        assert plan.plan_source == "default" and plan.fallback_reason.startswith("no_balance")
        assert plan.single == "Tiny"
        st = svc.cloud_status()
        assert st["counts"]["quota_exceeded"] == 1 and st["quota"] == {"used": 5, "limit": 5}
        assert st["counts"]["no_balance"] == 1

    def test_timeout_then_static_fallback_model(self):
        rules = Rules.model_validate({"routes": [{"when": {"format": "gen"}, "use": "dynamic"}],
                                      "fallback": {"provider": "ollama", "model": "tiny"}})
        svc, _ = make_service(FakeCloud("timeout"), rules=rules)
        plan = svc.plan_for(MSGS, Q10)
        assert plan.plan_source == "static" and plan.single == "Tiny" and plan.matched_rule == 0
        assert plan.fallback_reason.startswith("timeout")

    def test_cloud_no_candidates_is_an_error(self):
        svc, _ = make_service(FakeCloud("no_candidates"))
        with pytest.raises(ServiceError) as e:
            svc.plan_for(MSGS, Q10)
        assert e.value.code == "no_candidates"

    def test_fresh_cache_within_ttl_skips_the_cloud(self):
        cloud = FakeCloud(ttl_s=600)
        svc, _ = make_service(cloud)
        a = svc.plan_for(MSGS, Q10)
        b = svc.plan_for(MSGS, Q10)
        assert a.plan_source == "cloud" and b.plan_source == "cache" and len(cloud.requests) == 1


class TestModelsFromCloud:
    """The table's model list is fetched, cached in the config dir and becomes the pool."""

    def test_refresh_writes_cache_and_reloads_pool(self, tmp_path):
        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url.path == "/cloud/v1/pools/ollama-q4/models"
            return httpx.Response(200, json={
                "pool": "ollama-q4", "pool_version": "2026-10-01",
                "models": [{"id": "big", "provider": "ollama", "name": "org/Big", "family": "t",
                            "cost_input": 0.08, "cost_output": 0.40, "max_wq": None, "cold_load_ms": 4000},
                           {"id": "new", "provider": "ollama", "name": "org/New", "family": "t",
                            "cost_input": 0.02, "cost_output": 0.10, "max_wq": None, "cold_load_ms": None}]})

        # cloud_pool decides both the path asked for and where the answer is cached, so the client is
        # built from it — as production does (Service.__init__ warns when the two disagree).
        settings = Settings(config_dir=tmp_path, cloud_api_key="ock_test", cloud_pool="ollama-q4")
        pool = Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats={}, version="old")
        be = FakeBackend({"big": "hi", "new": "hi"})
        client = CloudClient("https://cloud.test", "ock_test", pool_name=settings.cloud_pool,
                            transport=httpx.MockTransport(handler))
        svc = Service(settings, backend=be, pool=pool, dispatcher=FakeDispatcher(), cloud=client)
        assert svc.refresh_models_from_cloud() == "2026-10-01"
        assert (tmp_path / "pools" / "ollama-q4" / "models.json").exists()
        assert svc.pool.version == "2026-10-01" and sorted(svc.pool.alias_of(m) for m in svc.pool.model_ids) \
            == ["big", "new"]
        assert svc.pool.stats == {} and svc.executor.pool is svc.pool          # light pool, no tables
        assert settings.effective_models_json == tmp_path / "pools" / "ollama-q4" / "models.json"
        assert "2 models, updated" in svc.models_refresh_note
        assert svc.refresh_models_from_cloud() is None                         # unchanged → no reload
        assert svc.models_refresh_note == "model list 2026-10-01 from the cloud (2 models, unchanged)"

    def test_a_pool_name_mismatch_is_reported(self, tmp_path, caplog):
        """The pool asked about and the pool the answer is cached under are set independently, so they
        can drift apart — this bit three times while the commercial pools were being added (the second
        time only because the default changed from ollama-q4 to mixed). The cache then lands where
        nothing reads it, and the daemon silently keeps the old list.
        """
        settings = Settings(config_dir=tmp_path, cloud_api_key="ock_test", cloud_pool="mixed")
        client = CloudClient("https://cloud.test", "ock_test", pool_name="ollama-q4",
                             transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})))
        with caplog.at_level("WARNING"):
            Service(settings, backend=FakeBackend({}),
                    pool=Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats={}),
                    dispatcher=FakeDispatcher(), cloud=client)
        assert "cloud pool mismatch" in caplog.text
        assert "ollama-q4" in caplog.text and "mixed" in caplog.text

    def test_refresh_keeps_connection_fields_and_the_effort_in_the_id(self, tmp_path):
        """The cloud owns the measured facts, the daemon owns how to reach a model.

        A refresh must not overwrite the whole row: that would (a) drop `backend` / `base_url` /
        `attribution` — the cloud never calls an LLM so it cannot supply them — and (b) force
        `reason_effort` to "", which changes a commercial model's statistics id from
        `claude-haiku-5-5_medium` to `claude-haiku-5-5` and so loses its statistics.

        The xAI row is here because Anthropic needs no `stream_usage`: with the Anthropic row alone,
        a refresh could drop that field without any assertion noticing, and xAI and Google would
        stream with no usage at all, their token counts recorded as 0.
        """
        shipped = tmp_path / "shipped.json"
        shipped.write_text(json.dumps({"version": "x", "models": [
            {"family": "claude", "name": "claude-haiku-5-5", "alias": "claude-haiku-5-5",
             "reason_effort": "medium", "provider": "anthropic", "backend": "messages",
             "cost_input": 0.10, "cost_output": 0.50, "cost_unit": "usd_per_mtok",
             "context_window": 1000000, "logprobs": False, "rpm": 30, "concurrency": 4,
             "attribution": ["user_id"], "decoding": {"effort": "medium", "temperature": None}},
            {"family": "grok", "name": "grok-4.3", "alias": "grok-4.3", "reason_effort": "low",
             "provider": "xai", "backend": "openai_compat", "base_url": "https://api.x.ai/v1",
             "cost_input": 1.25, "cost_output": 2.50, "cost_unit": "usd_per_mtok",
             "context_window": 1000000, "logprobs": False, "rpm": 30, "concurrency": 4,
             "attribution": ["safety_identifier"], "stream_usage": True,
             "decoding": {"effort": "low", "temperature": None}},
        ]}))

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={
                "pool": "commercial-api", "pool_version": "2026-10-13",
                "models": [{"id": "claude-haiku-5-5", "provider": "anthropic",
                            "name": "claude-haiku-5-5", "reason_effort": "medium", "family": "claude",
                            "cost_input": 0.10, "cost_output": 0.50, "cost_unit": "usd_per_mtok",
                            "context_window": 1000000, "logprobs": False,
                            "max_wq": None, "cold_load_ms": None},
                           # the answer carries no stream_usage: ModelInfo has no such field, because
                           # how to call a vendor is not something the cloud knows
                           {"id": "grok-4.3", "provider": "xai", "name": "grok-4.3",
                            "reason_effort": "low", "family": "grok",
                            "cost_input": 1.25, "cost_output": 2.50, "cost_unit": "usd_per_mtok",
                            "context_window": 1000000, "logprobs": False,
                            "max_wq": None, "cold_load_ms": None}]})

        # cloud_pool decides both the request path and where the answer is cached
        # (Settings.cloud_models_cache); production builds the client from the same field.
        settings = Settings(config_dir=tmp_path, models_json=shipped, cloud_api_key="ock_test",
                            cloud_pool="commercial-api")
        pool = Pool(meta_by_mid=model_meta_from_list(MODEL_LIST), stats={}, version="old")
        client = CloudClient("https://cloud.test", "ock_test", pool_name=settings.cloud_pool,
                             transport=httpx.MockTransport(handler))
        svc = Service(settings, backend=FakeBackend({}), pool=pool, dispatcher=FakeDispatcher(),
                      cloud=client)
        assert svc.refresh_models_from_cloud() == "2026-10-13"

        cached = json.loads((tmp_path / "pools" / "commercial-api" / "models.json").read_text())
        rows = {m["alias"]: m for m in cached["models"]}
        row = rows["claude-haiku-5-5"]
        # the effort survives, so the statistics id is rebuilt as the measurement wrote it
        assert row["reason_effort"] == "medium"
        assert sorted(model_meta_from_list(cached["models"])) == ["claude-haiku-5-5_medium", "grok-4.3_low"]
        # how to reach it comes from the shipped table, not from the cloud's answer
        assert row["backend"] == "messages" and row["attribution"] == ["user_id"]
        assert row["rpm"] == 30 and row["concurrency"] == 4
        assert row["decoding"] == {"effort": "medium", "temperature": None}
        # the measured facts come from the cloud
        assert row["provider"] == "anthropic" and row["cost_unit"] == "usd_per_mtok"
        assert row["logprobs"] is False and row["context_window"] == 1000000

        # `stream_usage` is a connection fact as well: without it the OpenAI-compatible backend does not
        # send `stream_options.include_usage`, and the vendor streams the answer with no usage at all.
        grok = rows["grok-4.3"]
        assert grok["stream_usage"] is True
        assert grok["backend"] == "openai_compat" and grok["base_url"] == "https://api.x.ai/v1"
        # the Anthropic row never had one, and it must not gain one
        assert "stream_usage" not in row

    def test_refresh_reloads_the_pool_when_only_the_connection_fields_drifted(self, tmp_path):
        """A cache written by an older daemon holds a stale way of calling a vendor.

        The cloud answers with the same pool version and the same models, so neither the version nor the
        alias set tells the daemon anything. Only the connection fields differ — here `stream_usage`,
        which an older version dropped on every refresh. Without this the repaired cache would sit on
        disk unused until the next restart, and the whole run would keep streaming with no usage.
        """
        shipped = tmp_path / "shipped.json"
        grok = {"family": "grok", "name": "grok-4.3", "alias": "grok-4.3", "reason_effort": "low",
                "provider": "xai", "backend": "openai_compat", "base_url": "https://api.x.ai/v1",
                "cost_input": 1.25, "cost_output": 2.50, "cost_unit": "usd_per_mtok",
                "context_window": 1000000, "logprobs": False, "rpm": 30, "concurrency": 4,
                "attribution": ["safety_identifier"],
                "decoding": {"effort": "low", "temperature": None}}
        shipped.write_text(json.dumps({"version": "x", "models": [{**grok, "stream_usage": True}]}))

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={
                "pool": "commercial-api", "pool_version": "2026-10-13",
                "models": [{"id": "grok-4.3", "provider": "xai", "name": "grok-4.3",
                            "reason_effort": "low", "family": "grok",
                            "cost_input": 1.25, "cost_output": 2.50, "cost_unit": "usd_per_mtok",
                            "context_window": 1000000, "logprobs": False,
                            "max_wq": None, "cold_load_ms": None}]})

        settings = Settings(config_dir=tmp_path, models_json=shipped, cloud_api_key="ock_test",
                            cloud_pool="commercial-api")
        # the pool in memory is what an older cache produced: same version, same model, no stream_usage
        stale = Pool(meta_by_mid=model_meta_from_list([grok]), stats={}, version="2026-10-13")
        assert stale.meta_by_mid["grok-4.3_low"].get("stream_usage") is None
        client = CloudClient("https://cloud.test", "ock_test", pool_name=settings.cloud_pool,
                             transport=httpx.MockTransport(handler))
        svc = Service(settings, backend=FakeBackend({}), pool=stale, dispatcher=FakeDispatcher(),
                      cloud=client)

        # reloaded, though the version is equal
        assert svc.refresh_models_from_cloud() == "2026-10-13"
        assert svc.pool.meta_by_mid["grok-4.3_low"]["stream_usage"] is True

    def test_declared_models_travel_to_the_cloud_and_gate_comes_back(self):
        cloud = FakeCloud(kind="confidence_gate", single="tiny")
        rules = Rules.model_validate({"models": [{"ref": {"provider": "ollama", "model": "my-ft:latest"},
                                                  "quality": 8}]})
        svc, be = make_service(cloud, rules=rules)
        be.installed = ["big", "mid", "tiny", "my-ft:latest"]
        plan = svc.plan_for(MSGS, Q10)
        req = cloud.requests[0]
        assert req["declared"] == [{"id": "my-ft:latest", "quality": 8.0}]
        assert "my-ft:latest" in req["candidates"]
        assert plan.kind == "confidence_gate" and plan.gate == {"model": "Tiny", "esc": "Big", "theta": 0.5}
        assert plan.steps == ["Tiny"] and plan.escalation == "Big"


class TestLiveStatus:
    def test_daemon_status_endpoint_and_probe(self):
        svc, _ = make_service(FakeCloud())
        svc.plan_for(MSGS, Q10)
        c = TestClient(create_app(svc.settings, service=svc))
        body = c.get("/v1/status").json()
        assert body["pid"] and body["uptime_s"] >= 0 and body["excluded"] == [] and body["loaded"] == []
        assert body["cloud"]["counts"]["cloud"] == 1 and body["classifier"]["available"]
        # no daemon listens on the settings' port in tests → the probe says None and status says so
        svc.settings.port = 1
        assert svc.probe_daemon(timeout_s=0.2) is None
        text, _ = svc.status_report()
        assert "Daemon: not running on 127.0.0.1:1" in text


class TestQuotaWording:
    def test_period_and_reset_time_stay_in_utc(self):
        from orchelio_daemon.cloud_client import quota_line, when_utc
        assert when_utc("2026-11-16T00:00:00Z") == "2026-11-16 00:00 UTC"
        assert when_utc("2026-11-05T09:30:00+00:00") == "2026-11-05 09:30 UTC"
        assert when_utc(None) == "?"
        assert quota_line({"used": 1234, "limit": 10000, "resets_at": "2026-11-16T00:00:00Z"}) == \
            "this period 1,234/10,000 calls, resets 2026-11-16 00:00 UTC"


class TestStatusReport:
    def test_cloud_reachable(self):
        svc, _ = make_service(FakeCloud())
        svc.plan_for(MSGS, Q10)
        text, code = svc.status_report()
        assert code == 0 and "Cloud: reachable (https://cloud.test), cloud API key ock_test" in text
        assert "ock_test…, this period 7/10,000 calls, resets 2026-10-01 00:00 UTC" in text
        assert "plan free" not in text                           # there are no plans to name
        assert "since start: cloud 1, cache 0" in text

    def test_no_counters_line_when_nothing_routed_and_no_daemon(self):
        # `<cmd> status` from the CLI: its own counters are all zero, so the line would only confuse
        svc, _ = make_service(FakeCloud())
        text, code = svc.status_report()
        assert code == 0 and "Cloud: reachable" in text and "since start" not in text

    def test_cloud_down_needs_attention(self):
        svc, _ = make_service(FakeCloud("down"))
        text, code = svc.status_report()
        assert code == 1 and "Cloud: NOT reachable (http_503" in text and "the cloud is not reachable" in text


class TestStatsFromEstimates:
    def test_accuracy_delta_and_sources_come_from_cloud_estimates(self):
        from orchelio_daemon.records import format_stats
        cloud = FakeCloud()
        svc, _ = make_service(cloud)
        svc.chat(RESERVED_MODEL_ID, MSGS, priority=Q10)
        cloud.mode = "down"
        svc.chat(RESERVED_MODEL_ID, MSGS, priority=Q10)          # stale cache
        s = svc.stats()
        assert s["plan_sources"] == {"cloud": 1, "cache": 1}
        c = s["vs_biggest"]
        # FakeCloud estimates: chosen acc 0.55 vs baseline 0.80 → −25 pt over the 2 executed requests
        assert c["expected_accuracy_delta_pt"] == -25.0 and c["accuracy_n"] == 2
        text = format_stats(s)
        line = next(ln for ln in text.splitlines() if ln.startswith("Plan from: "))
        assert "cloud 1" in line and "cache 1" in line and "decided locally" in line
        assert "expected accuracy -25.0 pt" in text


class TestPlanCache:
    def test_key_and_eviction(self):
        from orchelio_core.route import Features, Plan
        f = Features(category="GENERAL", format="gen", input_tokens=10, priority=Q10,
                     candidates=["Big", "Mid"])
        k1 = PlanCache.key(f, loaded={"big"}, conf_supported=True)
        k2 = PlanCache.key(f, loaded={"big"}, conf_supported=True)
        k3 = PlanCache.key(f, loaded=set(), conf_supported=True)
        assert k1 == k2 and k1 != k3
        c = PlanCache(max_entries=2)
        p = Plan(kind="single", steps=["Big"])
        c.put(k1, p, ttl_s=0, now=100.0)
        c.put(k3, p, ttl_s=10, now=100.0)
        c.put(("other",), p, ttl_s=0, now=100.0)
        assert len(c) == 2 and c.get(k1, now=100.0, fresh=False) is None      # oldest evicted
        assert c.get(k3, now=105.0, fresh=True) is p and c.get(k3, now=111.0, fresh=True) is None
        assert c.get(k3, now=111.0, fresh=False) is p


class TestHttpSurface:
    def _client(self, cloud):
        svc, _ = make_service(cloud)
        return TestClient(create_app(svc.settings, service=svc)), svc

    def test_plan_source_header_and_explain(self):
        c, svc = self._client(FakeCloud())
        r = c.post("/v1/route", json={"messages": MSGS})
        assert r.status_code == 200 and r.headers[PLAN_SOURCE] == "cloud"
        # the same shape again: answered from the cache, and explain says so
        r2 = c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS})
        assert r2.status_code == 200 and r2.headers[PLAN_SOURCE] == "cache"
        rid = r2.headers["X-Request-Id"]
        rec = svc.record(rid)
        assert rec.plan_source == "cache" and rec.estimates["baseline"]["id"] == "big"
        assert "Plan from cache" in rec.summary(svc.pool)
        svc.cloud.close()

    def test_fallback_is_visible_in_header_and_explain(self):
        c, svc = self._client(FakeCloud("down"))
        r = c.post("/v1/chat/completions", json={"model": RESERVED_MODEL_ID, "messages": MSGS})
        assert r.status_code == 200 and r.headers[PLAN_SOURCE] == "default"
        summary = c.get(f"/v1/explain/{r.headers['X-Request-Id']}").json()["summary"]
        assert "Plan from default (http_503" in summary


def test_the_connection_to_the_cloud_is_kept_open_between_requests():
    """A fresh TLS handshake costs 300+ ms from far away; the client keeps the idle connection as long
    as the cloud's nginx does (KEEPALIVE_S), instead of httpx's 5 s default."""
    from orchelio_daemon.cloud_client import KEEPALIVE_S, CloudClient

    c = CloudClient("https://cloud.example", "ock_x", pool_name="mixed")
    try:
        assert KEEPALIVE_S == 300.0
        assert c._client._transport._pool._keepalive_expiry == KEEPALIVE_S
    finally:
        c.close()


class TestUsageHeartbeat:
    def test_a_daemon_with_nothing_cached_still_reports_once_per_poll_interval(self, tmp_path, monkeypatch):
        """With no cached use there would never be a report, and the web's "last report" and the
        cloud's plausibility check would take a healthy daemon for an old one. So an empty report
        goes every cloud_poll_s, and a report with items resets that clock."""
        cloud = FakeCloud()
        svc, _ = make_service(cloud, config_dir=tmp_path)
        assert svc.report_usage()["accepted"] == 0           # first tick: a heartbeat
        assert cloud.reports[-1]["items"] == []
        assert svc.report_usage() is None                    # not again right away
        svc._last_report_ts -= svc.settings.cloud_poll_s + 1
        assert svc.report_usage() is not None                # after the interval
        assert cloud.reports[-1]["items"] == [] and len(cloud.reports) == 2


# ── the streamed speed axis reaches the cloud, the cache and the selection
#
# A streamed
# answer is read as it arrives, so the wait ends at the first visible character; completion time is the
# right axis only when the caller needs the whole answer. Three things have to hold for that to work.
class TestStreamedSpeedAxis:
    def test_a_streamed_chat_tells_the_cloud(self):
        """`stream: true` on /v1/chat/completions becomes `streaming: true` in the cloud request."""
        cloud = FakeCloud()
        svc, _ = make_service(cloud)
        svc.plan_for(MSGS, Q10)
        svc.plan_for(MSGS, Q10, streaming=True)
        assert [r["streaming"] for r in cloud.requests] == [False, True]

    def test_the_two_are_different_cache_entries(self):
        """The decisions differ, so the cache must not answer one with the other."""
        cloud = FakeCloud()
        svc, _ = make_service(cloud)
        svc.plan_for(MSGS, Q10)
        n = len(cloud.requests)
        svc.plan_for(MSGS, Q10)                       # same shape → served from the cache
        assert len(cloud.requests) == n
        svc.plan_for(MSGS, Q10, streaming=True)       # different axis → asks the cloud again
        assert len(cloud.requests) == n + 1

    def test_the_key_distinguishes_them(self):
        from orchelio_core.route import Features
        from orchelio_daemon.cloud_client import PlanCache
        base = dict(category="GENERAL", format="gen", input_tokens=10.0,
                    priority=Q10, candidates=["Mid"])
        k1 = PlanCache.key(Features(**base), loaded=set(), conf_supported=False)
        k2 = PlanCache.key(Features(**base, streaming=True), loaded=set(), conf_supported=False)
        assert k1 != k2
        # and the key survives a round trip through the file format
        assert PlanCache._key_from_json(PlanCache._key_to_json(k2)) == k2

    def test_a_local_rows_measured_first_character_is_sent(self):
        """The daemon's own calibration measured it, so the cloud can weigh local models too. The prompt
        length goes with it: the cloud prices the difference against the request's own input."""
        cloud = FakeCloud()
        svc, _ = make_service(cloud)
        name = svc.pool.name_of("Mid")
        # a copy: `make_service` hands every service the same module-level SPEED dict, so mutating it
        # in place would leak this row into the next test
        svc.pool = replace(svc.pool, speed_by_name={
            k: (dict(v, ttft_ms=1083.6, ttft_in_tokens=180) if k == name else v)
            for k, v in svc.pool.speed_by_name.items()})
        svc.plan_for(MSGS, Q10, streaming=True)
        row = cloud.requests[-1]["speed"][svc.pool.alias_of("Mid")]
        assert row["ttft_ms"] == 1083.6 and row["ttft_in_tokens"] == 180

    def test_speed_is_sent_for_local_models_only(self):
        """Contract §11.2: the speed of a commercial model is the provider's and is measured by the
        cloud; the daemon sends its own measurements, which are of the local models."""
        from orchelio_core.route import Features
        svc, _ = make_service(FakeCloud())
        meta = {mid: (dict(m, provider="openai") if mid == "Mid" else m)
                for mid, m in svc.pool.meta_by_mid.items()}
        pool = replace(svc.pool, meta_by_mid=meta)
        features = Features(category="GENERAL", format="gen", input_tokens=10.0, priority=Q10,
                            candidates=["Big", "Mid"])
        req = svc.cloud.build_request(features, pool, max_alternatives=3, loaded=set(), conf_supported=False)
        assert req["candidates"] == ["big", "mid"]            # both are still candidates
        assert set(req["speed"]) == {"big"}                   # but only the local one's speed is sent

    def test_a_row_without_a_measurement_sends_none(self):
        """A model this machine has not calibrated yet simply omits the field (no null, no zero)."""
        cloud = FakeCloud()
        svc, _ = make_service(cloud)
        svc.plan_for(MSGS, Q10, streaming=True)
        for row in cloud.requests[-1]["speed"].values():
            assert "ttft_ms" not in row and "ttft_in_tokens" not in row
