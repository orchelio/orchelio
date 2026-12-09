"""Contract §11.10: the usage statistics a daemon reports, and the notice of a newer version (§11.5).

What matters most here is what is *not* sent: no single request, no time of day, no request id, no
User-Agent, and no name the user made up."""

from __future__ import annotations

import json
import time

import httpx
from fastapi.testclient import TestClient
from test_app import MSGS  # sibling test module
from test_cloud import FakeCloud, make_service  # sibling test module

from orchelio.branding import RESERVED_MODEL_ID, package_version
from orchelio_daemon import usage_stats
from orchelio_daemon.app import create_app
from orchelio_daemon.records import Record


class StatsCloud(FakeCloud):
    """FakeCloud that also takes statistics reports and can name a newest version."""

    def __init__(self, *args, latest: str | None = None, stats_mode: str = "ok", **kwargs):
        super().__init__(*args, **kwargs)
        self.latest, self.stats_mode = latest, stats_mode
        self.stats: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/cloud/v1/stats":
            if self.stats_mode == "down":
                return httpx.Response(503, json={"error": {"code": "cloud_unavailable", "message": "x"}})
            body = json.loads(request.content)
            self.stats.append(body)
            return httpx.Response(200, json={"accepted": sum(i["n"] for i in body["items"]),
                                             "rejected": 0, "details": []})
        resp = super().handler(request)
        if request.url.path == "/cloud/v1/status" and resp.status_code == 200 and self.latest:
            return httpx.Response(200, json={**resp.json(), "latest_daemon_version": self.latest})
        return resp


def rec(**over) -> Record:
    base = dict(request_id="req_1", created=time.time(), priority={}, routed=True, alias="mid",
                chosen="Mid", category="CODE", format="code", plan_source="cloud", total_ms=1000.0,
                router_ms=20.0, client="curl",
                calls=[{"alias": "mid", "ms": 980.0, "prompt_tokens": 100, "completion_tokens": 30}])
    base.update(over)
    return Record(**base)


class TestClientFamily:
    def test_known_tools_get_their_name_and_the_rest_is_other(self):
        f = usage_stats.client_family
        assert f("OpenAI/Python 1.51.0") == "openai-python"
        assert f("OpenAI/JS 4.20.1") == "openai-node"
        assert f("curl/8.7.1") == "curl"
        assert f("litellm/1.44.0") == "litellm"
        assert f("python-httpx/0.27.0") == "python"
        assert f("Mozilla/5.0 (Macintosh)") == "browser"
        assert f("AcmeCorp-Internal-Billing-Bot/3.1") == "other"
        assert f("") == "unknown" and f(None) == "unknown"
        assert all(f(ua) in usage_stats.CLIENTS for ua in ("x", "OpenAI/Python 1", "", "node"))


class TestFold:
    def test_requests_of_one_kind_become_one_line_of_sums(self):
        svc, _ = make_service(StatsCloud())
        items = usage_stats.fold([rec(), rec(request_id="req_2", streamed=True, ttft_ms=300.0),
                                  rec(request_id="req_3", error="backend_unavailable: x", calls=[])],
                                 svc.pool)
        [it] = items
        assert (it["routing"], it["provider"], it["model"], it["client"]) == ("ai", "ollama", "mid", "curl")
        assert (it["n"], it["errors"], it["streamed"]) == (3, 1, 1)
        assert (it["tokens_in"], it["tokens_out"]) == (200, 60)          # the failed one adds nothing
        assert it["total_ms"] == 2000.0 and it["router_ms"] == 60.0
        assert (it["ttft_ms"], it["ttft_n"]) == (300.0, 1)
        assert it["day"] == time.strftime("%Y-%m-%d", time.gmtime())

    def test_the_way_of_routing_is_told_apart(self):
        assert usage_stats.routing_of(rec(routed=False, plan_source="")) == "direct"
        assert usage_stats.routing_of(rec(plan_source="cache")) == "ai"
        assert usage_stats.routing_of(rec(plan_source="static")) == "rules"
        assert usage_stats.routing_of(rec(plan_source="default")) == "default"

    def test_a_users_own_model_name_and_a_strange_client_are_not_sent(self):
        svc, _ = make_service(StatsCloud())
        items = usage_stats.fold([rec(alias="acme-secret-finetune:v7", client="AcmeBot/1.0"),
                                  rec(request_id="req_2", alias=None, chosen=None, calls=[],
                                      error="invalid_request: x")], svc.pool)
        text = json.dumps(items)
        assert "acme" not in text.lower()
        assert {(i["provider"], i["model"], i["client"]) for i in items} == {
            ("other", "other", "unknown"), ("none", "none", "curl")}

    def test_an_item_has_no_field_that_could_carry_text_or_identify_a_request(self):
        svc, _ = make_service(StatsCloud())
        [it] = usage_stats.fold([rec(request_id="req_SECRET", rationale="secret why",
                                     trace=["secret trace"], decision="secret decision")], svc.pool)
        assert set(it) == {"day", "routing", "provider", "model", "category", "format", "client", "n",
                           "errors", "failovers", "streamed", "tokens_in", "tokens_out", "total_ms",
                           "router_ms", "ttft_ms", "ttft_n"}
        assert "secret" not in json.dumps(it).lower()


class TestReporting:
    def _client(self, cloud, **settings):
        svc, _ = make_service(cloud)
        for k, v in settings.items():
            setattr(svc.settings, k, v)
        return TestClient(create_app(svc.settings, service=svc)), svc

    def test_ai_routing_and_a_named_model_are_both_reported_once(self):
        cloud = StatsCloud()
        c, svc = self._client(cloud)
        ua = {"User-Agent": "OpenAI/Python 1.51.0"}
        assert c.post("/v1/chat/completions", headers=ua,
                      json={"model": RESERVED_MODEL_ID, "messages": MSGS}).status_code == 200
        assert c.post("/v1/chat/completions", headers=ua,
                      json={"model": "tiny", "messages": MSGS}).status_code == 200
        assert c.post("/v1/route", json={"messages": MSGS}).status_code == 200    # ran nothing: not counted
        resp = svc.report_stats()
        assert resp["accepted"] == 2
        [body] = cloud.stats
        assert {(i["routing"], i["model"], i["client"], i["n"]) for i in body["items"]} == {
            ("ai", "mid", "openai-python", 1), ("direct", "tiny", "openai-python", 1)}
        assert body["daemon"]["version"] == package_version()
        assert body["daemon"]["install"] in ("pip", "docker") and body["daemon"]["python"].count(".") == 1
        assert "OpenAI/Python" not in json.dumps(body) and MSGS[-1]["content"] not in json.dumps(body)
        assert svc.report_stats() is None                    # nothing new: nothing is sent
        assert len(cloud.stats) == 1

    def test_a_report_the_cloud_did_not_take_goes_with_the_next_one(self):
        cloud = StatsCloud(stats_mode="down")
        c, svc = self._client(cloud)
        c.post("/v1/chat/completions", json={"model": "tiny", "messages": MSGS})
        assert svc.report_stats() is None
        cloud.stats_mode = "ok"
        assert svc.report_stats()["accepted"] == 1

    def test_switched_off_sends_nothing(self):
        cloud = StatsCloud()
        c, svc = self._client(cloud, usage_stats=False)
        c.post("/v1/chat/completions", json={"model": "tiny", "messages": MSGS})
        assert svc.report_stats() is None and cloud.stats == []
        assert svc.start_stats_reporter() is None
        assert "usage statistics: off" in svc.status_report()[0]

    def test_what_happened_while_switched_off_is_not_sent_after_switching_on(self):
        cloud = StatsCloud()
        c, svc = self._client(cloud, usage_stats=False)
        c.post("/v1/chat/completions", json={"model": "tiny", "messages": MSGS})
        svc.settings.usage_stats = True
        assert svc.report_stats() is None and cloud.stats == []      # the time before stays unsent
        c.post("/v1/chat/completions", json={"model": "tiny", "messages": MSGS})
        assert svc.report_stats()["accepted"] == 1                   # only what came after

    def test_without_a_key_nothing_is_sent(self):
        svc, _ = make_service(None, key=None)
        assert svc.usage_stats_on is False and svc.report_stats() is None

    def test_what_happened_without_a_key_is_not_sent_once_there_is_one(self):
        cloud = StatsCloud()
        c, svc = self._client(cloud)
        key, svc.cloud.key = svc.cloud.key, None
        c.post("/v1/chat/completions", json={"model": "tiny", "messages": MSGS})
        svc.cloud.key = key
        assert svc.report_stats() is None and cloud.stats == []

    def test_a_streamed_answer_is_counted_when_it_is_finished_with_its_first_character_time(self):
        cloud = StatsCloud()
        c, svc = self._client(cloud)
        with c.stream("POST", "/v1/chat/completions",
                      json={"model": "tiny", "messages": MSGS, "stream": True}) as r:
            rid = r.headers["X-Request-Id"]
            for _ in r.iter_lines():
                pass
        got = svc.record(rid)
        assert got.done is True and got.streamed is True and got.ttft_ms is not None
        svc.report_stats()
        [it] = cloud.stats[0]["items"]
        assert (it["streamed"], it["ttft_n"]) == (1, 1)

    def test_a_stream_that_still_runs_is_not_counted(self):
        svc, _ = make_service(StatsCloud())
        running = rec(request_id="req_running", calls=[], error="backend_unavailable: x")
        svc._remember(running, final=False)
        assert svc.record("req_running").done is False and svc.store.unreported_stats() == []
        svc._remember(running)
        assert [r.request_id for r in svc.store.unreported_stats()] == ["req_running"]

    def test_status_says_that_statistics_are_on(self):
        svc, _ = make_service(StatsCloud())
        text, code = svc.status_report()
        assert code == 0 and "usage statistics: on" in text and "USAGE_STATS" not in text


class TestNewerVersion:
    def test_versions_compare_as_numbers(self):
        n = usage_stats.newer_version
        assert n("1.0.0", "1.0.1") == "1.0.1" and n("1.9.0", "1.10.0") == "1.10.0"
        assert n("1.0.0", "1.0.0") is None and n("1.1.0", "1.0.9") is None
        assert n("1.0", "1.0.0") is None and n("1.0", "1.0.1") == "1.0.1"
        assert n("1.0.0.dev3", "1.0.1") is None and n("1.0.0", "") is None and n("1.0.0", "latest") is None

    def test_status_names_a_newer_version_without_making_it_a_problem(self):
        svc, _ = make_service(StatsCloud(latest="999.0.0"))
        text, code = svc.status_report()
        assert code == 0 and "999.0.0 is available" in text and "pip install -U" in text

    def test_nothing_is_said_when_this_is_the_newest(self):
        svc, _ = make_service(StatsCloud(latest=package_version()))
        assert "is available" not in svc.status_report()[0]
        svc.refresh_cloud_state()
        assert svc.newer_version() is None

    def test_serve_learns_of_it_from_the_first_status_read(self):
        svc, _ = make_service(StatsCloud(latest="999.0.0"))
        svc.refresh_cloud_state()
        assert svc.newer_version() == "999.0.0"
